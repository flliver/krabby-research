# 2026-11-25_hw1124_full_retrain: experiment record

**Merged 2026-12-14:** the full tree is now on main in this directory (merge of `robot-stand-network-retrain` @ `0809db28`, branch `feat/hw1124-policy-of-record`); the record below was written before that merge.

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch
`robot-stand-network-retrain` at `0809db28`, under
`parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-25_hw1124_full_retrain/`.

Tagged on origin 2026-12-14: `exp/hw1124-full-retrain-2026-11-30` (`0809db28`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** worked. The whole omni lineage was retrained from scratch on plant `A15+B_hw1124`, as run H19,
  and every stage was gated. On 2026-11-30 Nick answered "Yes, bake", and H19 was baked as the omni policy of
  record in the branch's `policy/` (commit 0809db28). Nothing was pushed or merged, and main's `policy/` is
  unchanged.
- **Question:** what do you get by retraining every network of the omni policy of record from scratch on the
  measured-leg plant, following the recipe of record stage by stage?
  - Nick's ask (2026-11-25) was: "lets run a from scratch re-train, the full pipeline on the new geometry".
  - The stages were walker, payload, rod-speed DR, rough terrain, depth student and the stand nets.
  - The lineage was then compared with its gates and with the old nets run unchanged on the same plant.
- **What ran:** the base was HEAD bf81842e. PLAN.md was audited in 4 passes (AUDIT.md) and approved on 2026-11-26
  ("Go").
  - Plant `A15+B_hw1124`, a 159.3 kg robot with the YH8-523D 500 N hip. It is selected with
    `KRABBY_LEG_GEOMETRY=hw_2026_11_24`, `KRABBY_HIP_ACTUATOR=yh8_500` and `KRABBY_HEX_SPAWN_Z=0.940`, plus the
    hw1124 variant USD.
  - Seed 19 throughout. The sim was force-free (D2).
  - Decisions D1-D17 are in the CHARTER, for example plant-derived apex offset D5 and the 0.733 m h_meas line
    D6/D9. Thresholds v1.2 were amended for the plant.
  - Stage 1 ran with `pipeline.py run --run H19` on the campaign's `pipeline.yaml` (the Task 4 recipe), from
    2026-11-26 18:20.
  - The post-T* chain (TDR, RT, student, stands) was driven by `scripts/hw_queue.py` / `hw_queue_launch.sh`.
  - Two report-only runs followed: the step-8 zero-shot control (`scripts/hw_zs_launch.sh`) and the student
    terrain read (`hw_szs_launch.sh`).
  - The chain took 68.8 h of wall-clock (2026-11-26 18:20 to 2026-11-29 15:05).
- **Result:** the heads, all on `A15+B_hw1124` (REPORT §1):

  | Head | Checkpoint | sha8 | Gate |
  |---|---|---|---|
  | Walker T* | p3c model_28991 | 108a36f4 | stable to 270 kg |
  | Walker of record, TDR | model_31990 | a3b201c1 | G1 FAIL-REGRESSION, accepted by Nick |
  | Depth student PICK | c35000 | 8327babd | selection PASS, N PASS |
  | Stand net SN | model_4000 | e27177dd | PASS 35/35 |
  | Stand net SH | model_5000 | 3cdde4bf | PASS 101/101 |

  - TDR is T* plus 3000 iterations of rod-speed DR. Nick accepted its G1 FAIL-REGRESSION on 2026-11-28 ("Accept").
  - There is no rough-terrain walker: both RT candidates regressed, so the pick pool was empty.
  - Against the record's nets run zero-shot on this plant (`results/H19/p2/zs/zs_n.json`), every new net is
    non-inferior on every row. At the x0.7 rod-speed, 90 kg cell: student 0.995 vs C1S 0.715, walker 1.000 vs
    c1 0.640.
  - The SH gate: TDR + SH 101/101 against c1 + SH_RT 99/101.
  - Terrain: PICK vs C1S on slopes b3 success is 0.475 vs 0.195, and on ledge_down b2 0.850 vs 0.595
    (`results/H19/rt/szs_read.json`).
  - Outputs:
    - result files: `results/H19/` and `H19/`;
    - the bake: `policy/h19_*` on the branch;
    - run dirs: hardlinked into the main checkout's `parkour/logs/rsl_rl/` and the stand outputs;
    - eval stamps: under `parkour/logs/rsl_rl/gait_eval/omni_phases/H19/` and `parkour/outputs/omni_plan/`.
- **How we know:** every stage verdict is a gate file under `results/H19/`. Examples are `rsd/g1.json`,
  `stand/main/gates/sh.json` and `sn.json`, and `rt/selection.json`. Each one is logged in the CHARTER DATA log.
  - The SN/SH "HALT" reads were a reader-key bug, not a capability failure. It was fixed in de0f0ab3 and
    re-read; the pre-fix files are kept as `gates/*.keymismatch_20261129.json`.
  - At the bake, two independent verifiers passed it. `bundle_policy.py --check` was OK.
- **What it means:** on the branch, H19 is the sim reference for the measured leg. It is not a hardware release.
  - The nets use rod forces of 4-16 × the 500 N rating. For example, unloaded walking at hip p90 needs 3654 N
    (REPORT §5).
  - The plant exists only on this branch. A merge needs Nick's call on the default plant's mass (194 lb here,
    350 lb on main) and a Task 4 relock.
  - A stand net pairs only with the walker whose estimator it carries: the eval refused SH_RT beside TDR.
- **Don't repeat / try instead:**
  - Each network has one training seed. Same-seed training replays bit for bit, so a rerun is not a new sample.
  - Neither RT recipe beat TDR on this plant, for undetermined reasons. Don't expect the +509/+1009 RT arms to add
    terrain skill here.
  - Run the eval of a stand net beside its own walker. The first zero-shot launch lost 1 GPU-h to this.
  - Keep disk headroom. Payload rows used ~26 GB raw per stage, and the 150 GB guard halted p3b.
  - Force-aware training waits on the MEAS f1 bench test. Camera use of PICK is untested.
- **Source records:** on `robot-stand-network-retrain` @ 0809db28, under
  `experiments/2026-11-25_hw1124_full_retrain/`:
  - `REPORT.md`
  - `BAKE_PLAN.md`
  - `CHARTER.md`
  - `PLAN.md`
  - `AUDIT.md`

  Also on the branch: `crab_hex_omni_task/policy/manifest.yaml` (the 2026-11-30 BAKE header).
