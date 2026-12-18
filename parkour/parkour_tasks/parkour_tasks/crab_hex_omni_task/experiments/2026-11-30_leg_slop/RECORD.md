# 2026-11-30_leg_slop: experiment record

Recorded on main 2026-12-14; the experiment's scripts, results and planning documents were landed on main 2026-12-18
(P6a1 PR 2). This folder's other files (`CHARTER.md`, `D3_BRIEF.md`, `PLAN.md`, `DESIGN.md`, `scripts/`, `results/`) are
byte-identical to the tag `exp/leg-slop-2026-12-02` (`f7f41a29`, on branch `robot-stand-network-retrain-leg-slop`, which was
cut from `robot-stand-network-retrain` @ 0809db28, the H19 bake). Nothing was left on the tag: all 20 of its files are
here (`results/slop_params_v0.json` had already landed with the shared code in PR #40). The scripts are unchanged and keep
their hard-coded desktop paths (the Isaac venv, the robot logs, `outputs/omni_plan/leg_slop/`).

Tagged on origin 2026-12-14: `exp/leg-slop-2026-12-02` (`f7f41a29`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** failed. The goal, a stand net that stands and holds height on the real sloppy legs, was not
  reached. The slop model itself was built and verified. The zero-shot sweep then showed that no retraining can fix
  the standing height on the robot runner's inputs. On 2026-12-02 Nick chose D3 = A: no training and no
  posture-map shift. The campaign is closed.
- **Question:** robot run 8 showed the toes sinking 38-76 mm under load while every hip and knee count stayed
  constant, which is 8-15× the sim's sag. The flex is downstream of the encoders. The experiment set out to model
  that slop in the stand-net sim, wide and variable per leg and per episode. It then asked whether the H19 stand
  net needs a retrain to stand and hold height under it.
  - Nick's direction: "build the slop in based on the logs and make it variable … dont rely on precisely measures
    parameters from this robot".
  - D1: no geometry refit.
  - D4: the stand net's inputs are built exactly as the runner's `ObsBuilder` builds them.
- **What ran:** plant `A15+B_hw1124` (the knobs refuse any other plant), with the H19 heads:
  - SH (beside the TDR walker) and the scripted R_h;
  - the robot data was runs 2-8 on `feat/hall-calibration-end-detection` @ 9922c9e3, under
    `firmware/fixround-inputs/2026-11-30/runs/`.

  The steps:
  1. Step 1 drew centres from those logs (`scripts/slop_centres.py` → `results/slop_params_v0.json`).
  2. Step 2 built the slop physics behind default-off knobs:
     - springs: `KRABBY_DR_SLOP_KV`, `_RATIO`, `_ZETA`, `_PLAY`;
     - yaw: `_YAW`;
     - offsets: `_TOE`, `_HOME_HIP`, `_HOME_KNEE`;
     - actuators: `_DEADZONE`, `_BREAKAWAY`, `_RAMP`;
     - rod-side observations: `_ROD_OBS`.

     D4 runs with `SH_RUNNER_OBS=zeros` (or `live`).
  3. Step 3 was a Kit check (`scripts/slop_kit_check.py`).
  4. Step 4 covered the doses and a bitwise replay (`scripts/slop_rows.py replay`).
  5. Step 5 was a zero-shot sweep (`scripts/slop_sweep.py`, read by `scripts/slop_read.py`): 13 cells, 26 rows and
     12 tables, ~2.9 GPU-h.
- **Result:** the tables are 0.635 m, 400 envs per cell, "stood" = |h - h_cmd| <= 4 cm. Values are SH / R_h.
  The source is the CHARTER step 5 entry and `D3_BRIEF.md`; the per-table stood counts are in
  `results/step5_read.md`.

  | Cell | Stood | Falls | Height vs command |
  |---|---|---|---|
  | Rigid + D4 | 400 / 400 | 0 / 0 | -0.2 / -0.4 cm |
  | Centre slop | 64 / 71 | 1 / 0 | -5.5..-9.3 / -5.8..-9.5 cm |
  | Full range | 81 / 88 | 98 / 35 | -6..-8 / -6..-7 cm |

  - Family ends (SH): soft springs 0 stood, -13 cm; stiff springs 16 stood, -6..-8 cm; offsets at max 0 stood,
    +11 cm. Slowest actuators and maximum yaw backlash both stood 400 / 400.
  - Runs are in `outputs/omni_plan/leg_slop/`; the sweep log is `logs/sweep.log` there.
- **How we know:**
  - Step 3 passed its pre-registered lines or post-hoc re-reads, which are labelled as such.
  - The default-path bitwise replay matches the bake's SH row (`results/step4_replay_SLOPRB2_a3b201c1.json`).
  - In the rigid + D4 cell the stand net's executed residual is 0.000 on every stand step (15.2 % non-zero in the
    bake). The posture map q(h) alone does the standing.
  - Under slop every K3 miss is the 4 cm height clause, not a fall, except at the full range's extremes.
  - The runner's inputs carry no height signal: the scan is the commanded h minus 0.3, and the IMU is zeros. A live
    IMU cell changed nothing (63 vs 64 / 400 stood).
- **What it means:**
  - On the robot, the stand test runs the posture map as it is, beside the H19 SH. The standing height is treated
    as uncalibrated: the sim puts it -13..+12 cm from the command, larger at taller commands and path dependent.
  - The table catch is set from the real belly (about 3 cm under it), not from the command.
  - The slop knobs and D4 stay default-off. A merge needs Nick's yes and a Task 4 relock.
  - Material, and outside the plan: the H19 walker falls in 65-95 % of episodes with soft springs, while walking.
- **Don't repeat / try instead:**
  - Don't fine-tune SH under slop to fix the standing height. Its inputs have nothing to correct with.
  - What would make the height trainable is a sensor that measures it: a downward range finder, or a depth camera
    filling scan columns 89-196.
  - A posture-map shift (option B) can remove only a guessed mean of a spread wider than the 4 cm gate. A
    tape-measured robot height at 2-3 commands would be a better basis.
  - Untested ideas: R_h fell less than SH at the full range (35 vs 98 / 400), and option D (run R_h on the robot)
    was offered. A full-range live-IMU cell (~12 min GPU) was offered and declined.
- **Source records:** all on main now, in this folder: `CHARTER.md`, `D3_BRIEF.md`, `PLAN.md`, `DESIGN.md`,
  `results/step5_read.md`, `results/step3_check.md`, `results/slop_centres.md`; the scripts are in `scripts/`.
