# 2026-12-09_sn3_real_stand: experiment record

Recorded on main 2026-12-14; the experiment's scripts, results and planning documents were landed on main 2026-12-18
(P6a1 PR 2), at the state of the run-11 refit: this folder's other files are byte-identical to the tag
`exp/sn3-run11-replay-2026-12-11` (`be22d77a`, on branch `robot-stand-network-retrain-real-r11`), except the two items
below. The robot's run-11 data and the laptop's RUN11-REPORT.md are in `sn3-run11-20261211.zip` on branch
`origin/sn3-run11-data-20261211` at `347d21ac`.

Tagged on origin 2026-12-14: `exp/sn3-run11-replay-2026-12-11` (`be22d77a`) and `exp/sn3-real-stand-2026-12-10` (`4ed68eea`). The tag keeps this exact tree reachable if the branch is deleted. The second tag is the stand net as exported, before the run-11 replay.

**Left on the tags, not on main (35.6 MB; main has no LFS, and this export is not run on v0.3):** the step-5 export's
20 golden sequences `exports/step5/golden/seq_00.json` .. `seq_19.json` (34,443,603 bytes) and `exports/step5/stand_net.onnx`
(1,172,375 bytes, sha256 455a7389c96258d8...). Both tags hold them, byte-identical, under the same paths in
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-12-09_sn3_real_stand/`; the rest of
`exports/step5/` (`golden_report.json`, `sn3_export.json`, the maps and q table) is here. The scripts are unchanged and
keep their hard-coded desktop paths (the sn3-data bundle `~/krabby/sn3-data/bundle`, the Isaac venv).

- **Outcome:** failed. The stand net passed its sim gates (G3 excepted, accepted as a known limit) and was exported, but on
  the real robot run 11 (2026-12-11) ended "NET: NOT PASSED", and the sim replay of that run did not reproduce it.
- **Question:** REQ sn3 (laptop, 2026-12-07), PLAN-DRAFT steps 4-5: build the posture map, bands and current-sense function
  the laptop's runner needs (step 4, STEP4 DATA), then train a stand-network student on a sim plant matched to the real
  robot and export it for a robot run (step 5).
- **What ran:**
  - Branch `robot-stand-network-retrain-real`, cut from 93128968. Plant A15+B_hw1124 + L1 (Nick accepted L1 on
    2026-12-10: 159.3 kg, play 7 mm, per-leg kv 4.0/4.0/4.0/4.0/4.0/5.5 kN/m, fitted clearances 0.24 1.56 2.50 2.13 1.04
    0.00 in). Inputs: the laptop's bundle `~/krabby/sn3-data/bundle/`.
  - Step 4: `scripts/sn3_maps.py`, `sn3_res0.py`, `sn3_cs.py`; STEP4 DATA re-issued after host fix lists r1/r2 and relayed
    at 88ff630d (export branch `sn3-step4-exports-20261210` @ 865de13f).
  - Step 5: train_v2 launched 2026-12-10 12:04:09 at ba3dd04e: `sn3_train.py --mode train --num-envs 1024 --iters 200
    --mb-per-iter 128 --buffer-rows 2500000` (fit_plant_share 0.25, nominal_share 0.05), warm start H19 SH `model_5000`
    (3cdde4bf), DAgger with the closed-loop teacher. Eval of record eval_v2 at 09269130 (16 nominal + 16 fitted-plant +
    112 box draws, 60-s hold); replay eval_v2r with `--record-imu` scored by `scripts/sn3_g5_runner.py`.
  - Robot run 11 (`standdrive-net-20261211-151431`, 23.0-in table, 3.0-in rise), run on the laptop: export of record
    d7bc9ce7 (ONNX md5 efe06381), stand_drive c60be1f0, fw3 hallcal-1130 4746dd19-REV3 on all three boards.
  - sn3r1 (step 1 of the host's run-11 plan, Nick's OK 2026-12-11 16:50): branch `robot-stand-network-retrain-real-r11`
    from 4ed68eea, `scripts/sn3_r11_{inputs,replay,read,fit}.py`; open-loop replay of run 11 (arm S, servo, 16 draws; arm K,
    the robot's logged joint positions, 2 draws) and a joint refit over 12-07, 8b runs 2-3 and run 11.
- **Result:**
  - Sim: student `train_v2/model_200.pt` (sha256 cf12c0fd708d504c...). Gates: G1 level PASS (roll 0.988, pitch 1.000), G2
    belly PASS (30/32 = 0.9375), G3 loaded FAIL (8/144 = 5.6 %, all box draws, MR leg on low MR floors; control 9/144,
    teacher 2/144), G4 falls PASS (0), G5 as coded FAIL (one nominal run, 4.168 deg) but PASS on the runner's 1-s median
    rule (worst 3.942 deg), G6 PASS. Exported to `exports/step5/` (ONNX sha256 455a7389c96258d8...). Gates in
    `results/step5_eval_v2/gates.json` and `g5_runner.json`; eval under `parkour/outputs/omni_plan/sn3_real/eval_v2`.
  - Robot, run 11: N0 passed; step N drove 12.9 s, then the IMU guard stopped it at h_lim +2.54 in of the +3.0 asked. The
    1-s median pitch had moved +4.05 deg (limit 4.0), from -2.87 (front up) to +1.18 (front down). NET: NOT PASSED.
  - Replay: not reproduced. At 12.91 s arm S reaches +2.58 deg pitch change (median; range 2.10..2.78) and arm K +2.72,
    against the gyro's +4.54. The sim tracks the robot until about 7 s, then plateaus. The refit did not converge (2 rounds,
    the cap; linear predictions missed by 57-91 %); no tested point reproduced run 11's end pitch. Files in
    `results/run11_replay/`.
- **How we know:** sim verdicts are `sn3_gates.py`'s statistics in gates.json (REPORT.md section 2); the robot verdict is
  RUN11-REPORT.md's Outcome section; the replay verdict is its pre-declared rule (end pitch within +3.4..+5.4 deg, level
  crossing within 7.5 +- 2 s, |droll + 0.23| <= 1 deg), on which S failed the first two.
- **Corrections in the records:** current sense's "FL never active" on run 11 does not mean FL was unloaded: arm K reproduces
  it with FL fully loaded (load fraction 1.04), so current sense gives no evidence of an unloaded FL. The laptop's first-read
  claims were corrected by its checker (trip at +12.91 s, not +13.02; the 6-s "rock" was a sway; neutral 4-5 deg front
  down, not 1.75). train_v1 was voided (old basis) and is neither exported nor a warm start.
- **What it means:** Nick's decision after the eval (2026-12-10) was to export model_200 with G3 as a known limit and keep
  robot use his call. The laptop's analysis puts run 11's nose-down in the trained network (FL hip held short, MR/RR hips
  pushed out, the same pattern with perfect inputs). The replay finds at least 1 deg of the nose-down outside joint
  kinematics plus rigid floors, acting mostly after about 7 s; no plant change is recommended from the fit. Steps 2-4 of the
  host's run-11 plan were not done.
- **Don't repeat / try instead:**
  - Don't expect a wider IMU band alone to pass: the laptop's checker estimates a 5-deg limit would still have tripped.
  - Don't refit FL floor / FL homes / table rise / IMU zero to close run 11: the family lacks the missing degree.
  - Don't read current-sense inactivity as an unloaded leg.
  - Try instead (records' candidates, none tested): fine-tune on a sim matched to the run data; a force-limited actuator
    model (the sim FR hip sits at about 2x rated while the robot's FRHL slowed to 8 c/s); leg/frame compliance and creep,
    foot slip; a front-vs-rear belly-gap reading at the end of a stand; ML floor +0.5 (best one-step point, unverified at
    the fitted point); a tilt watch after an IMU stop on the laptop runner.
- **Source records:** on main now, in this folder: `REPORT.md`, `CHARTER.md`, `STEP4_DATA.md`,
  `results/run11_replay/REPORT.md`; the step-5 export's goldens and ONNX are on the tags (above); on
  `origin/sn3-run11-data-20261211` @ `347d21ac`: `sn3-run11-20261211.zip` -> `sn3-run11-20261211/RUN11-REPORT.md`.
