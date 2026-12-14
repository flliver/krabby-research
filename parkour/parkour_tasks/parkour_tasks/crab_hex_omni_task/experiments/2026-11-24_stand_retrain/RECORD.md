# 2026-11-24_stand_retrain: experiment record

**Merged 2026-12-14:** the full tree is now on main in this directory (merge of `robot-stand-network-retrain` @ `0809db28`, branch `feat/hw1124-policy-of-record`); the record below was written before that merge.

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch
`robot-stand-network-retrain` at `0809db28`, under
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-24_stand_retrain/`.
It ran as card job "REQ stand1", posted by the desktop build host for the robot-laptop session. Nick steered every
decision point.

Tagged on origin 2026-12-14: `exp/hw1124-full-retrain-2026-11-30` (`0809db28`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** worked. It built the opt-in measured-leg plant `A15+B_hw1124`, which matches the robot's
  measurements. A short, force-free fine-tune of the stand net on that plant matched its teacher. The report scopes
  the net as "a kinematic reference, not something to run on the robot as is".
- **Question:** two things.
  - Bring the sim leg in line with the 2026-11-24 robot measurements (follows `2026-11-24_leg_geometry_fit`).
  - Retrain the stand network on it with the `2026-10-11_stand_network` / `2026-10-13_stand_height` recipe, and
    compare with the stand nets of record in `policy/rt_stand_net/` (SH_RT model_5000, SN_RT model_4000).
- **What ran:** the branch was cut from `robot-stand` @ 5fb6439b.
  - Nick's Q1: the hip commits 194bcf87 and 4cbe9e00 were cherry-picked onto the branch.
  - The measured plant came from repeated refits (`scripts/refit_leg.py`, v1 to v4), each fitted to DATA replies
    from the laptop. Each plant was checked in Isaac (`scripts/pose_check_isaac.py`).
  - Plant `KRABBY_PLANT=A15+B_hw1124` expands to:
    - the USD `assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda`;
    - `KRABBY_LEG_GEOMETRY=hw_2026_11_24`;
    - `KRABBY_HIP_ACTUATOR=yh8_500`;
    - `KRABBY_HEX_SPAWN_Z=0.940`.
  - Fine-tune `SH_HW1124_FT_s19` (Nick: "run a short fine tuning run now, force free"). It used the SH_RT recipe:
    DAgger of the scripted controller R_h, mask arm, seed 19, deadband 0.25, trim branch, 1024 envs.
  - It ran 1500 iterations, warm-started from SH_RT (`model_5000.pt`, 6f8b558e) with its height column kept
    (`SH_KEEP_HEIGHT_COL=1`, `SN_PLANT` override). c1 did the walking, and the starts were walk-handover only.
  - It ran 17:29-18:13 at 1.75 s/iter. The exact command line is not stated in the records.
- **Result:** refit v4 (`results/refit_leg_v4.json`) gives:
  - hip -42.3 to +67.9 deg at 5.27 counts/mm, through an equivalent four-bar;
  - knee interior 19.5 to 132.8 deg on a femur-mounted knee;
  - the femur pivot 2.56 in ABOVE the belly;
  - a settled height of 0.913 m and a stand range of 0.602-1.289 m.

  The fit's toe positions minus the ruler, in inches: A (-0.8, +0.9), B (+2.6, -0.3), C (+1.7, -0.8),
  D (-0.4, -1.1).

  Fine-tune, student over iterations 1000-1499, against SH_RT on its own plant
  (`results/compare_stands.json`):

  | Measure | Fine-tune | SH_RT |
  |---|---|---|
  | Reached / homed | 0.856 / 0.801 | 0.843 / 0.791 |
  | Fell | 0 | 0.36 % |
  | Height error, mean / p90 | 8.3 / 10.8 mm | 6.3 / 8.2 mm |

  The imitation MSE went from 0.0055 to 0.0011. The checkpoint is `model_1500.pt`, sha256 57d8e8bb… It is in the
  MAIN checkout's `parkour/outputs/omni_plan/stand_height_stand1/runs/` and is not bundled in `policy/`.
- **How we know:**
  - Isaac reproduces the plant's numpy kinematics exactly at the four poses (`results/pose_check_isaac.json`).
  - Curled-knee belly contact starts at hip 906-938 (knee 0) and 972-999 (knee 24). The robot touched at 941-1003.
    With the knee at 157 / 175, the full sweep clears the belly by 7.05 / 8.42 in.
  - The fine-tune table above.
  - A fresh-context fable review found 9 items, each resolved with Nick or fixed.
  - The build host checked commit dcb270af. Its training, settle-force and height-range checks confirmed §c, and
    its corrections are in REPORT §f.
- **What it means:** the sim has a named plant for the measured leg, and the legacy leg code stays bit-identical
  when the plant is unset. Force is the central risk, because the plant is force-free:
  - Statics on the plant (`results/statics_v4_plant.json`) need 493 N per rod at 0.60 m, 639 N at the 0.913 m
    neutral and 692 N at 1.35 m on six feet. The tripod needs 1.55-2.0 kN. The rods are rated ~500 N.
  - In the settled sim stance the PD holds the hip rods at ~1.70 kN and the knee rods at ~0.96-1.03 kN
    (`results/settle_hw.json`).
  - The FL hip mount bolts flex visibly under the hanging leg.

  This plant fed `2026-11-25_hw1124_full_retrain`.
- **Don't repeat / try instead:**
  - Don't run this fine-tuned net on the robot. Wait for force-aware training after the MEAS f1 bench test.
  - Use refit v4 and `statics_v4_plant.py`, not the preliminary fit or `statics_refit_prelim.json`. The first report
    took its statics from those.
  - The measured hip triangle cannot reproduce the measured femur angles. The real rotation axis is open, and the
    plant uses an equivalent linkage. If the real lever is 4.75 in, rod forces are ~22 % higher.
  - Before any merge, Nick decides the default plant's mass: 194bcf87 moves A15+B from 350 lb to 194 lb. A Task 4
    relock is also due.
  - Kit's close() can swallow errors: smoke 1 exited rc 0 silently. Read the trainer output, not just the exit code.
  - Table, random-fold and ground starts still use the legacy hip-plate model (not ported).
- **Source records:** on `robot-stand-network-retrain` @ 0809db28, under `experiments/2026-11-24_stand_retrain/`:
  - `CHARTER.md` (decision and DATA log)
  - `REPORT.md` (§a-§f)
  - `results/compare_stands.json`
  - `results/refit_leg_v4.json`
  - `results/statics_v4_plant.json`
  - `results/settle_hw.json`
  - `results/pose_check_isaac.json`
