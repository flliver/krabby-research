# 2026-10-26_sen0581_cameras: experiment record

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch `worktree-sen0581-cameras` at
`2a3e3c51`, under `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/`.

Tagged on origin 2026-12-14: `exp/sen0581-cameras-site-teacher-2026-10-31` (`2a3e3c51`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** worked. The campaign delivered its STOP-C recommendation (S2 belly-edge side cameras, E1 end cameras,
  BINN 1) and a default-off SEN0581 sensor model; the learned reconstruction probe did not separate the finalist rigs,
  so the placement ranking rests on visibility, clearance and floor-strike measurements (REPORT.md "Recommendation").
- **Question:** the ask of 2026-10-26: put four DFRobot SEN0581 depth cameras (a rebadged Sipeed MaixSense-A010,
  100 × 100 iToF, 70 × 60°) into the omni sim with that camera's specs and dynamics, then probe placement and angle.
  Nick named two spots (side cameras between the two rear legs, looking through the legs; below the centre hip, for
  the lower legs) and asked whether a low camera could hit the floor. Done meant a default-off sensor model with v0
  still bitwise, a visibility and mechanics probe on F19's real gait, a learned paired reconstruction probe on the
  finalists, and a recommendation for Nick's pick (PLAN.md §0).
- **What ran:** plant A15+B, policy of record F19 (T\* walker + SH_T4F19 stand net) (REPORT.md line 3). Code on a
  campaign branch cut from origin/main `ab390e6f` (PLAN.md §6); the records give no commit hash for the runs (git log
  on the branch shows the rig and campaign as `240935f8`, the CPU follow-ups as `69d59f6c` and `88c89179`). Knobs:
  `KRABBY_OMNI_CAMERA_RIG` (`v0` default | `R_S1_E1`…`R_S4_E2` | `C0`) and `KRABBY_OMNI_S81_{FAR_RUN, BINN, TARGETS,
  SENSOR, TIMING, GRAZING, FOV, EXTRINSICS}` (CHANGELOG.md). Sensor modelled as a multi-mesh ray-caster on the real
  link meshes with the D4 corruption stack, D3 capture clock / latency and D7 ±5 mm / ±2° extrinsic jitter.
  - Step 5 Isaac smoke, including a v0 replay of the F19 student c28000 on `field_light__omni` seed 1 via
    `gate_row.sh` (LOG.md).
  - Steps 8 / 9 via `scripts/queue_p8p9.sh`: `probe_isaac/` (40 cameras on T\* rows suite, field_hard, holes,
    hwalkstop, hraise) and `probe_floor/` ((a) T\* field_hard falls, seeds 1+2; (b) 225 limp drops; (c) the SH_T4F19
    K3 stand-net job, 15 cells × 100 envs, seeds 1+2).
  - Phase C learned reconstruction (`probe_recon/`; queue scripts `scripts/queue_phaseC.sh`,
    `queue_phaseC_train.sh` on the branch): 5 rows, 81,221 samples, 15 GB, finalists R_S2_E1 / R_S3_E1 / R_S4_E1 +
    C0, 2 seeds each, ZERO and SHUF controls under β 10 cm and β 2 cm, sensor D4 + D7 on, D3 latency omitted.
  - CPU follow-ups on user request: `probe_cpu/height_inboard/` (side face lowered vs belly edge) and
    `probe_cpu/tibia_rescore/` (own-tibia rule).
- **Result:** (REPORT.md tables)
  - All six feet visible (worst foot): R_S2_E1 99–100 % (97–98), R_S3_E1 100 (100), R_S4_E1 100 (98), R_S1_E1 95–97
    (83–89), C0 72–73 (15–19).
  - Lower tibia, own-tibia rule (CPU), walking: S3 94, S2 90 (94 at toe 10 / pitch 50), S4 88, S1 81, C0 74 %.
  - Walking leg clearance: S2 123 mm, S3 97, S1 80, S4 20. S4 sinks into the supported 0.635 m stand table (−43 mm)
    and a limp leg touches it in 10–11 / 225 drops; S2 and S3 keep ≥ 40.8 mm over that table.
  - End mounts: leading-face ground band at the 1.5 m far limit E1 95–97 % vs E2 92–95; at the 1.35 m stance 93–95
    vs 63–66; tie at far ≥ 2.0 m. Both sink 35–39 mm into the terrain in ≈ 40 % of limp tumbles.
  - Phase C: all four rigs useful vs ZERO (pooled ring D: S2 +0.063 [0.040, 0.091], S3 +0.057, S4 +0.063, C0 +0.043),
    no rig separates from another pooled. Geometric baseline, pit cells: S2 11.3, S3 11.9, S4 11.9, C0 15.3, flat
    18.7 cm; 100 px beats 50 px by 0.75–1.05 cm for every finalist.
  - Outputs on the branch: `probe_isaac/results/summary.md`, `probe_floor/results/summary.md`, `probe_recon/results/`
    (`read_ring_mae`, `read_hazard_mae`, `geom_*`, `geom_pairwise.md`), `probe_recon/train/comparator_choice.json`,
    `smoke/run2/geom.json`, the final sensor spec `cameras_s81.yaml`. Where the 15 GB Phase C collection is kept is
    not stated in the records.
- **How we know:** step 10's pre-registered rule (reject only a leg within 10 mm of the walking envelope; rank on
  feet and lower tibia, then clearance and floor strike) dropped S1 on visibility and sent R_S2_E1, R_S3_E1, R_S4_E1 +
  C0 to Phase C (LOG.md, step 10). Phase C used a paired rule fixed before any test number (95 % bootstrap CI of the
  per-episode difference must exclude 0 and exceed both seed spreads); two amendments, recorded before the full-run
  numbers, fixed a pilot trainer that collapsed to the flat prior and added a geometric baseline. The STOP-C
  recommendation was independently checked (fable · high), which verified every Phase C number; its corrections were
  applied. Step 5 passed all checks and the campaign code reproduced a clean origin/main F19 student replay bitwise.
- **What it means:** recommendation: S2 sides (lens (0.146, ±0.55, −0.184) m, toe 10–20°, pitch 50–60° down) + E1
  ends (lens (±0.381, 0, −0.133) m, pitch 60–70°) + BINN 1; S3 is the fallback; S4 is not recommended as built. S2 is
  a clearance / floor-strike call between near-equals on visibility, and E1 vs E2 depends on the benched far limit.
  The follow-on `2026-10-27_s81_student` took it up: Nick settled that rig as the ZED 2i restored plus S2 sides
  (rotated 180°) and one E1 rear camera (that campaign's PLAN.md §0).
- **Don't repeat / try instead:**
  - Don't rank mounts with per-rig students distilled from T\*: a 10 cm bump moves T\*'s actions by only 0.002–0.010,
    so they would rank on noise; a policy-level test needs a foot-local privileged teacher and a foot-scale hazard
    row (PLAN.md §7).
  - Don't use the strict 4 cm lower-tibia rule: it scored the tibia plate hiding its own centreline and reversed the
    walking order (strict S4 > S3 > S2 vs own-tibia S3 > S2 > S4). Count first hits on the leg's own tibia / footpad.
  - Pilot a reconstruction probe's trainer on train / val before the full run; the first one collapsed to the flat
    prior (premature early stop). The accepted fix is in `probe_recon/README.md` ("Trainer fix").
  - In `crab.usda` each leg's Hip and Femur meshes have coincident surfaces; merge them per leg before comparing
    first-hit labels between casters.
  - The holes row is survivor-biased (T\* falls in 89 / 100 episodes); don't read its visibility as a ranking row.
  - Sensor ranges marked GUESS are pre-bench: bench the far limit (decides E1 vs E2), latency, noise, BINN 2 noise
    and ANTIMMI; pin UNIT = 0, BINN = 1, FPS 19. Recess the end cameras or add a bumper.
- **Source records:** `REPORT.md`, `PLAN.md`, `LOG.md`, `CHANGELOG.md` (all under the branch path above); the rig
  settlement is from `../2026-10-27_s81_student/PLAN.md` on the same branch.
