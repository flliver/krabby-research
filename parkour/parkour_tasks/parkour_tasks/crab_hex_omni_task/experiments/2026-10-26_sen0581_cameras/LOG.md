# SEN0581 camera campaign — execution log

Newest last. Plan: `PLAN.md` (audited). Spec: `cameras_s81.yaml`.

## 2026-10-27 — steps 2–4: code (default off)

- New: `config/crab_hex/omni_camera_s81.py` (pure registry + knobs + tripwire), `config/crab_hex/omni_s81_rig.py`
  (rig builder, probe cameras), `mdp/omni_s81_camera.py` (phased multi-mesh camera), `mdp/omni_s81_math.py`
  (sensor model, binning, frame ring), `mdp/omni_s81_depth.py` (depth term + extrinsic event). Edits:
  `crab_hex_omni_env_cfg.py` (early s81 branch in `_apply_student_sensors`), `omni_knobs.py` (camera knobs
  re-exported; `apply_omni_knobs` refuses an s81 rig on a task without student cameras).
- Knob `KRABBY_OMNI_CAMERA_RIG` (default `v0`) + 8 `KRABBY_OMNI_S81_*` knobs (refused under v0).
- Review fixes: ring depth now accounts for physics-step jitter (`ceil(L / (1/fps - dt_phys)) + 2`); end-camera
  culled list (10 meshes) and the per-process private-RNG seeding recorded in the yaml.
- Tests: `tests/unit/test_s81_cameras.py` (125) + the knob / phase / payload / student suites: 620 passed, 5 skipped.

## 2026-10-27 — step 5: Isaac smoke (all pass)

| check | result |
|---|---|
| (a) tracked link poses vs `body_pos_w` | max pos err 0.0 m, rot err 0.097° over 155,050 comparisons |
| (b) footpads hit (purpose=guide Cubes) | every S1–S4 side probe sees ≥ 2 footpad px; CPU agrees |
| (c) Isaac vs independent warp-CPU cast | median \|Δd\| 1–4e-7 m; tie-aware first-hit agreement 1.0000 on all 18 probe cameras (`smoke/run2/geom.json`) |
| (c2) rig term sensor-off = `normalise(geometry_only(raw))` | max diff 0.0 over 1,301 frames |
| (d) cost, 192 envs, 4-camera rig (recorded) | 57 ms / policy step at 100×100 full meshes; 50×50 −10 %; culled meshes −25 %; per-call overhead dominates (each cast re-reads all 25 tracked views) |
| (e) sensor-on timing, 32 envs, 300 steps, 2 s episodes | pass: fps mean 14.3 Hz (U(10,19)), phases spread (quartiles 0.23/0.28/0.24/0.26), deliveries reconstruct exactly, ring cleared at reset, draws refresh |

**(c) first run failed, on a model fact, not the sensor.** Fine (per-link) first-hit labels agreed on only
93.6–98.5 % of off-edge pixels for S0–S2 and C0 (100 % for S3/S4/ends) while depth agreed to 1e-7 m. CPU per-link casts
on saved T* frames show why: in `crab.usda` each leg's Hip and Femur meshes have coincident surfaces — 31–41 % of
S0–S2 robot-hit rays (5 % S3, 0 S4/ends) hit MR/RR Hip and Femur at the same distance (< 0.1 mm), so the label is a
tie-break in both casters (Isaac: last writer; CPU merged BVH: arbitrary). The check now merges Hip+Femur per leg;
fine agreement is still reported. No step-8 metric (footpads, distal tibia, ground) depends on that label.
IsaacLab's known mesh-id write race (`utils/warp/kernels.py:227-243`, warp #1058) was tested directly on GPU: 0
occlusion mislabels in 29.5 M rays on a stacked-box scene (only exact ties differ), so no fix was adopted.

**v0 bitwise replay** (F19 student c28000, `field_light__omni` seed 1, gate_row.sh, the saved row's manifest shape):

| run | code | vs saved 2026-10-23 row | vs base |
|---|---|---|---|
| base | clean origin/main ab390e6f (separate checkout) | differs (from step 0–165) | — |
| edit | campaign worktree (v0 rig) | differs | **bitwise equal** (100 eps, every raw array) |
| base2 | clean origin/main, rerun | **bitwise equal** | differs |
| edit2 | campaign worktree, rerun | differs | **bitwise equal** |

The clean baseline itself lands in one of two bitwise-repeatable outcome classes (A = saved row = base2; B = base =
edit = edit2); the campaign code reproduces the baseline's class B bit for bit twice, so it changes nothing on v0. The
classes split at the depth-frame steps (action deltas ≈1e-6 at steps 0/5/10…) — the depth student's known
process-state sensitivity (memory: eval-process-state-sensitivity). Here no env write was involved and neither the
checkout path nor CPU load decides the class (base and base2 share a checkout; edit2 ran without the CPU probe); the
trigger is unidentified and was not pursued further.

## 2026-10-27 — steps 8/9 launched (`scripts/queue_p8p9.sh`)

Harnesses: `probe_isaac/` (40 cameras = step-7 set minus S0, all on the same trajectories; shakedown proved attaching
them leaves the rollout bitwise unchanged and the CPU cross-check passes 40/40) and `probe_floor/` (parts a/b/c).
Both independently reviewed: no blocking findings. Added before launch: a misjoined probe/raw-npz row is now fatal
in the reader; a partial reset is refused by the probe; part (a) gets a second seed (falls ≈12 per seed).

**Checklist 12 — hole row** (`holes__omni`: field_hard env + KINDS 0:0:1, SIZE_SCALE 0.6, DIFF 4:6, walls; T*,
seed 1, 100 eps): 89/100 episodes end in a fall (pitch-fwd 46, roll 39, pitch-back 4); median episode 0.37 of the
3675-step schedule (p10 0.23, mean 0.42). Below the 0.5 rule → **information only for step 8** (not a ranking row;
its visibility numbers are survivor-biased). Still used for Phase C: reconstruction error is paired per frame across
rigs, so pre-fall frames are valid data, and this is the only row with foot-scale hazards.

## 2026-10-27 — step 8 results (`probe_isaac/results/summary.md`)

All five rows ran (holes 508 s, suite 1018 s, field_hard 829 s, hwalkstop 1140 s, hraise 665 s): 0 probe/raw-npz
misjoins; the CPU cross-check on each row's own frames passes 40/40 cameras on every row (gate on the suite row).
IsaacLab's own first-hit ids differ from the probe's deterministic cast on 0.20–0.21 % of hit pixels, all ties on
coincident hinge surfaces, 0 races. Ranking rows: suite (500 eps sampled) and field_hard (100 eps; 12 falls).

Rigs, SENSOR ON (s15), suite / field_hard — all-6-feet visible % (worst foot) / lower tibia % / leading band % / ring %:

| rig | suite | field_hard |
|---|---|---|
| R_S1_E1 | 97 (89) / 27 / 96 / 84 | 95 (83) / 28 / 95 / 83 |
| R_S2_E1 | 100 (98) / 60 / 96 / 87 | 99 (97) / 59 / 95 / 85 |
| R_S3_E1 | 100 (100) / 62 / 96 / 89 | 100 (100) / 62 / 95 / 87 |
| R_S4_E1 | 100 (98) / 68 / 96 / 85 | 100 (98) / 66 / 95 / 83 |
| C0 | 72 (15) / 8 / 85 / 62 | 73 (19) / 7 / 84 / 61 |

- S1's weak cases are fwd/back walking (worst foot 57–70 %). Top-angle variants are within noise of nominal.
- Stance height (stand-net rows, sensor on), lower tibia at H 0.72 / 1.09 / 1.35 m: S2 50–54 / 63–65 / 31–32;
  S3 62–68 / 65–67 / 17–19; S4 46–53 / 71–74 / 12; S1 33–34 / 30–31 / 29. Feet stay 97–100 % for S2–S4 at all heights.
- End mounts, rig leading band: far 1.5 m E1 95–97 vs E2 92–95; far ≥ 2.0 m E2 96–99 vs E1 95–97 (tie); at the 1.35 m
  stand height E2's surround band falls to 63–66 % vs E1 93–95 %; at 0.72 m E2 92–94 vs E1 85–89.
- Sensor on costs 2–6 points of tibia / band / ring, never feet. Not modelled here: D3 latency and D7 extrinsic jitter.
- Ground and shadow rays include the real terrain in Isaac (pit floors can count as occluded), unlike step 7's flat plane.

## 2026-10-27 — step 9 results (`probe_floor/results/summary.md`)

Parts: (a) T* field_hard, crab_failure held 5 s past its trigger, seeds 1+2 (200 eps, 40 triggers); (b) limp drop,
drives off (max |torque| 0), 225 roll × pitch cells to 90°; (c) the SH_T4F19 K3 stand-net job, 15 cells × 100 envs,
seeds 1+2. Clearance = vertical, dense envelope (box + 10 mm bracket, S4 + 80 mm post) on the real terrain mesh;
negative = protrusion depth (no collider). FK ≤ 0.016 mm, corner re-cast ≤ 0.004 mm, dense ≤ corner (all checks pass).

| mount (nominal, worse side) | (a) field_hard + falls: terrain min / legs min | (b) limp: struck cells / legs min | (c) K3: struck eps s1+s2 / where |
|---|---|---|---|
| S1 side face | 160.7 mm / 80 mm | 0 / 80 mm | 0 (terrain min 136.5 mm) |
| S2 belly edge | 193.5 mm / 123 mm | 0 / 29.2 mm | 11+12, −31 mm: 0.457 m table only (below the stand net's ≥ 0.635 m range) |
| S3 belly, mid hip | 331.9 mm / 97 mm | 0 / 20.2 mm | 10+12, −31 mm: 0.457 m table only |
| S4 80 mm bracket | 324.4 mm / 20.4 mm | 0 / **0 mm (10–11 cells)** | 21+22, −112 mm: 0.457 m table AND the supported 0.635 m rod_min (−43 mm); 4 mm on 0.762 m |
| E1 end bottom | −36 mm (2 / 200 eps) / ≥ 150 | 93–96 / 225, ~35 mm | ground starts −13 to −32 mm (6–13 / 1500 eps); ~20 mm over tables |
| E2 end top | −39 mm (3–5 / 200 eps) / ≥ 150 | 89–96 / 225, ~36 mm | ground starts + low table −23 to −34 mm (12–25 / 1500 eps) |

- The part-c first read FAILED its own dense ≤ corner check (excess up to 680 mm on 60 of 115 M pairs). Diagnosed:
  every such pair has an envelope corner ≤ 0.0015 mm from the table footprint edge — the hook's float32 and the
  reader's float64 put it on opposite sides. The reader now keeps the corner value there (conservative) and passes
  only if every excess pair is such a tie. (A per-step table pose was also added to the hook and the part re-run; the
  table never moves, so it changed nothing.)
- Side-mount S4 leg contacts happen only in limp falls onto that side (roll 75–90°); the legs fold onto the post.

## 2026-10-27 — STEP 10 DECISION (decide-record-notify): finalists R_S2_E1, R_S3_E1, R_S4_E1 + C0

Rule (PLAN step 10): reject only for a leg within 10 mm inside the walking envelope → nothing rejected (S4 20.5 mm).
Rank side mounts on feet + lower tibia, then clearance and floor-strike margin.
- Feet: S2 = S3 = S4 (99–100 %, worst foot 97–100) ≫ S1 (95–97, worst 57–70 on fwd/back). Lower tibia at walking
  height S4 66–71 ≥ S3 62–67 ≥ S2 59–64 ≫ S1 28; at 1.35 m stance S2 31 > S3 17–19 > S4 12; at 0.72 m S3 > S2 ≥ S4.
- Clearance / strike: S2 ≥ S3 ≫ S4 (S4: 20.5 mm walking, leg contact in limp side falls, strikes the supported
  0.635 m table). S1 is never struck but is clearly worse on visibility → not a finalist.
- No side mount dominates on visibility (the tibia order flips with stance height), so all three go to Phase C:
  **R_S2_E1, R_S3_E1, R_S4_E1** (nominal angles; top-angle variants were within noise) + **C0** control.
- End mount **E1** for every finalist: leading band at the sim far limit 1.5 m 95–97 vs E2 92–95, and at the 1.35 m
  stand height 93–95 vs 63–66; E2 better only at 0.72 m stance (92–94 vs 85–89); tie at far ≥ 2.0 m. Floor-strike
  exposure is similar (both strike when the body lands on an end face). STOP-C presents E1 vs E2 as conditional on
  the benched far limit.
- Caveats carried: D3 latency and D7 extrinsics not in the step-8 visibility numbers; S4 post modelled as a
  20 × 20 mm column (GUESS); actuator capsules only in the CPU model.

## 2026-10-27 — Phase C pre-registration (before any Phase C number is read)

- Camera list `probe_recon/cameras/phaseC.json`: R_S2_E1, R_S3_E1, R_S4_E1, C0 (step-8 nominal poses).
- Data: suite, field_hard, holes (cadence 10), hwalkstop, hraise (cadence 20); sensor D4 + D7 on, far 1.5 m; **D3
  latency omitted** → optimistic for rig-vs-ZERO; stated at STOP-C.
- Nets: per rig 2 seeds, ZERO 2 seeds, **SHUF (shuffled images) 2 seeds**; 100 vs 50 px for one rig.
- Decision (PLAN step 12 + checklist 13): pooled row-balanced per-episode foot-ring MAE; X beats Y iff the 95 %
  bootstrap CI lower bound of the seed-pooled paired difference is > 0 AND > both rigs' seed spread. A rig is useful
  iff it beats ZERO by that rule; if it beats ZERO but not SHUF, it is reported as "useful, not confirmed against
  SHUF". If no rig is useful, Phase C is uninformative and the recommendation rests on Phase B (steps 7–10).
- Per-row verdicts on holes and field_hard and the hazard-cell MAE (cells > 5 cm) are always reported and break ties
  among useful rigs when the pooled comparison is not decisive; flat rows dilute the pooled metric.
- Resolution arm: run only if some rig is useful, on the rig with the best pooled VALIDATION MAE (not test).
- Pilot (holes, first rig + ZERO): information only; the full run proceeds regardless and no knob is tuned on it.

## 2026-10-27 — Phase C pilot: training failure → amendment (recorded before any full-run number)

Pilot (holes, 15.2 k samples, R_S2_E1 + ZERO, 2 seeds each): all four nets = the flat prior (held-out ring MAE 2.22 vs
prior 2.23 cm; best epoch 4). The diagnosis comes from TRAIN / VALIDATION curves only: the image net's train loss
tracks ZERO's (0.1155 vs 0.1181 at epoch 8) and its validation MAE never leaves the prior (1.94–1.95 cm), i.e. the
image pathway is not being used at all — an optimisation / design failure of the probe, not a finding about the
cameras. Running the full training unchanged would spend ~1 GPU-h to reproduce it, so the queue was stopped after
the pilot (the full collection continues; data is unaffected).

Amendment (deviates from the pre-registration only in the training procedure; the decision rule is unchanged):
1. Fix the trainer using the pilot's train/val splits only — no test-split metric is used to choose anything. The
   pilot's holes test numbers were read once (all four equal to the prior), which carries no tuning direction.
   Acceptance for the fix: on the pilot's VALIDATION episodes the image net clearly beats ZERO (ring and hazard MAE).
2. Add a non-learned geometric baseline per rig (unproject the rig's images with the nominal extrinsics, IMU
   roll/pitch and FK feet; no privileged state) as a SECONDARY analysis: it measures the terrain information in each
   rig's images directly. It is reported beside, and does not replace, the pre-registered learned rule.

## 2026-10-27 — Phase C amendment 2 (before any full-run number)

Trainer fix accepted on pilot VALIDATION only (`probe_recon/README.md` "Trainer fix"; review PASS except one item):
smooth-L1 β 10 cm, one-cycle LR 2e-3, 40 epochs (best-val checkpoint kept), centred input, parameter-free
LayerNorm on each camera feature. Pilot val (9 eps): every rig beats ZERO and SHUF on ring and hazard MAE (e.g.
R_S2_E1 1.67–1.73 / 19.5–19.8 cm vs ZERO 1.92–1.93 / 26.7–27.2); rigs do not separate on 9 episodes.

The independent review found the adopted β handicaps the uninformed nets on the ring metric (ZERO at β 2 cm reaches
1.84–1.85 cm on val; the rig-vs-ZERO ring verdict then reads "none" on 9 val episodes, hazard still separates).
Pre-registered fix:
- ZERO and SHUF are trained under BOTH β 10 cm and β 2 cm (2 seeds each). For each metric, the comparator is the
  procedure with the lower pooled (row-balanced) VALIDATION MAE for that metric — chosen before the test read.
- Rigs keep β 10 cm (pilot val showed β 2 cm leaves rigs at the prior); the decision rule itself is unchanged.
- The rig-vs-flat-prior comparison is reported too.

Geometric baseline (secondary, `s81_recon_geom.py`, review PASS): pilot val, primary variant — the side rigs halve
the pit-cell error (32 → 16–18 cm; C0 27 cm: 58 % coverage, ~28 % of its valid pixels are the robot); on all-cell
ring MAE no deploy-only variant robustly beats the flat prior (the train-selected dead-band win at 100 px vanishes at
50 px). Reading: the information is in the images for pits; open-ground ripple (~2 cm) and ±2° mount jitter set the
ring-MAE floor. Run on the full data with the test split written only at the final read.

## 2026-10-27 — Phase C read-out (`probe_recon/results/read_ring_mae`, `read_hazard_mae`, `geom_*`)

- Full collection: 5 rows, 81,221 samples, 15 GB; 12 cameras (R_S2_E1, R_S3_E1, R_S4_E1, C0). Training: 4 rigs × 2
  seeds (β 10 cm), ZERO / SHUF × 2 seeds under β 10 cm and β 2 cm. Comparator chosen on pooled validation
  (`train/comparator_choice.json`): ring → β 2 cm ZERO (val 1.151 vs 1.166 cm) and SHUF; hazard → β 10 cm ZERO
  (16.66 vs 17.20 cm) and SHUF. Test reads written after the choice.
- **Verdict (pre-registered rule): all four rigs USEFUL** (pooled ring D vs ZERO: S2 +0.063 [0.040, 0.091], S3
  +0.057, S4 +0.063, C0 +0.043; all also beat SHUF); **no rig separates from another pooled.** Per row: finalists
  beat C0 on field_hard; nothing separates on holes; flat rows images cost ≤ 0.023 cm. Hazard-cell gain vs ZERO
  3.8–4.0 cm for every rig.
- Resolution arm on R_S3_E1 (best pooled VALIDATION ring MAE, seed means S3 1.1002 / S2 1.1013 / S4 1.1037 / C0
  1.1149 cm): 100 px beats 50 px on field_hard and suite, ties on holes, not separated pooled.
- Geometric baseline (secondary, test): pit cells S2 11.3 / S3 11.9 / S4 11.9 / C0 15.3 / flat 18.7 cm; paired S2 >
  S3 +0.55 [0.13, 0.99], S2 > S4 +0.59 [0.19, 1.01]; finalists > C0 by 3.4–4.0; 100 px > 50 px by 0.75–1.05 for every
  rig (`geom_pairwise.md`). All-cell: every rig worse than flat; order S4 ≈ S2 > S3.

## 2026-10-27 — STOP-C recommendation (REPORT.md), independently checked (fable · high)

S2 side mounts (belly edge, rear-leg gap) + E1 end mounts (conditional on the benched far limit) + BINN 1; S3 as the
fallback; S4 not recommended as built. The independent check verified every Phase C number and the rule / amendment
application (comparator chosen on validation 1–3 s before the test reads; no test number seen earlier), and asked for
corrections now applied in REPORT.md: E2 field_hard fall count (3–5 / 200, not 1–2), clearances rounded in the unsafe
direction (S2 limp legs 29 mm, S3 20 mm; terrain minima to 0.1 mm), the E1 / E2 ground-start strikes, S2 framed as a
clearance / strike call between visibility equals (S2 is last of the three on walking-height tibia), the geometric
all-cell caveat, the holes survivor bias, the direction of the D3 and 50 px biases, and the 1.35 m E2 figure marked as
far-1.5 m only.

## 2026-10-27 — follow-up: side face lowered vs belly edge (`probe_cpu/height_inboard/`, user request)

CPU sweep at x 0.146: side-face y 0.640 at z −0.134 … −0.234, belly height z −0.184 at y 0.640 … 0.55; 9 facings,
step-7 frames and metric code; S1 / S2 anchors reproduce step 7 exactly (0 of 208 M entries differ). Reviewed.
- Feet: lowering the side-face mount 50 mm (H184, ~46 mm drop plate) matches S2 (99.6 / 99.5 vs 99.9 / 99.7 %);
  the occluder of S1's front foot is the same-side middle femur / hip plate; 98 % of the S1 → S2 feet gain is height.
- Tibia: the review showed the step-7 tibia rule (first hit within 4 cm of the axis point) mostly scores the near
  tibias' own wide plate; counting own-tibia hits, mean S1 84 / H184 90 / S2 93 %, real gap = far tibia 79 vs 88 %.
  This also inflates the step-7 / 8 tibia differences between S2 / S3 / S4 (not re-scored).
- Leg clearance is set by y (middle hip plate): 80.8 mm at every side-face height vs S2 122.3 mm. H184's box bottom
  equals S2's (table margin should match, not rerun in Isaac); z −0.234 would likely sink into the 0.635 m table.

## 2026-10-27 — lower-tibia re-score with the own-tibia rule (`probe_cpu/tibia_rescore/`, user request)

Re-cast the step-8 camera set on the step-7 frames (CPU); strict scores reproduce step 7 exactly (0 of 2.6 M values);
reviewed (independent per-link cast agreed on 44,430 / 44,430 points). Own-tibia rule = first hit on the leg's own
tibia / footpad (in effect a ~9 cm tolerance instead of 4 cm).
- Walking: S3 94 > S2 90 (94 at toe 10 / pitch 50) > S4 88 > S1 81 > C0 74 % (strict: S4 69 > S3 66 > S2 62 > S1 29 >
  C0 8). 1.35 m stance: S2 / S3 / S4 all 100 % (the strict S2 lead was the plate artefact). 0.72 m: S3 leads.
- The only real other-leg occlusion: far (front-row) tibia hidden by the middle leg's hip / femur — S1 28–39 %,
  C0 67.5 %, S2 3–8 %, S3 / S4 0. S4's deficit is out of frame.
- REPORT / yaml updated: S2 stays the recommendation (clearance call; S3 now has a slightly better lower-leg view:
  +1 to +4 points walking, better at 0.72 m, 26 mm less leg clearance); S2 facing widened to toe 10–20 / pitch 50–60
  (toe 10 / pitch 50 keeps the rear tibia in frame); S4 is last on lower tibia, not first.
