# SEN0581 depth cameras — placement campaign report

Campaign 2026-10-26 / 27, omni task, plant A15+B, policy of record F19 (T* walker + SH_T4F19 stand net).
Plan: `PLAN.md` (audited). Execution record: `LOG.md`. Sensor spec: `cameras_s81.yaml`. Code: `CHANGELOG.md`.

## Recommendation (STOP-C)

1. **Side cameras: S2 — the belly edge in the rear-leg (hardware M–R) gap**, one per side. Sim body frame lens
   (0.146, ±0.55, −0.184) m, toe 10–20° toward the hardware F-row legs (sim −x), pitch 50–60° down. Toe 10° /
   pitch 50° keeps the rear tibia in frame (lower tibia 94 % vs 90 % at the nominal toe 20° / pitch 60°) for ~3 points
   less foot-ring ground coverage; Phase C used the nominal pose.
   **This is a clearance / floor-strike call between near-equals on visibility**, not a visibility win. S2, S3 and S4
   all see the feet 99–100 % of the time. Lower tibia, re-scored with the own-tibia rule (CPU, below): at walking
   height S3 94 % ≥ S2 90–94 % > S4 88 %; at the tall 1.35 m stance all three see 100 %; at the low 0.72 m stance S3
   leads (69–80 % vs S2 59–77, S4 52–63). The learned probe does not separate them.
   What decides it: S2 has the largest leg clearance (123 mm walking vs S3 97 / S4 20; ≥ 29 mm in limp side falls vs
   S3 ≥ 20 / S4 contact) and no floor strike on any table the stand net supports (≥ 40.8 mm over the lowest one,
   0.635 m; it sinks only on the 0.457 m table, outside the stand net's range). Weak corroboration: in the geometric
   reconstruction S2 is the best side mount on pit cells (0.55–0.59 cm better than S3 / S4, ~5 %, one deterministic
   predictor, 52 episodes, a secondary analysis); on all-cell geometric error the order differs (S4 ≈ S2 > S3) and
   every rig is worse than predicting flat ground there. S2 is your "between the two rear legs" spot moved from the
   side face (S1) to the belly edge: S1 loses the far foot on forward / backward walking (worst foot 57–70 %) and its
   far (front-row) tibia, which the middle leg's hip / femur hides (58 % vs 92 %; lower tibia overall 81 vs 90 %).
   - S3 (belly under the middle hip) is a fallback with a slightly better lower-leg view (+1 to +4 points walking,
     clearly better at 0.72 m stance), at 26 mm less walking leg clearance (97 mm; limp falls ≥ 20 mm); same table
     margin (≥ 40.8 mm over 0.635 m; sinks only on the 0.457 m table).
   - **S4 (80 mm bracket under the hip) is not recommended** as built: the least lower tibia of the three (88 %; its
     front / rear tibias leave the frame), 20 mm from the middle femur while walking, a limp leg touches it in
     10–11 / 225 side falls, and it sinks into the supported 0.635 m stand table (−43 mm).
2. **End cameras: E1 — bottom of each end face** (lens (±0.381, 0, −0.133) m, pitch 60–70°). At the sim far limit
   1.5 m its leading-face ground band is 95–97 % vs E2's 92–95 %, and at the 1.35 m stance 93–95 % vs 63–66 % (an
   at-1.5 m figure: the CPU probe shows E2's deficit there vanishes at ≥ 2.0 m). **The E1 / E2 choice depends on the
   bench far limit:** at ≥ 2.0 m they tie on the band and E2 (top) is better at the low 0.72 m stance, so decide on
   mechanics then. Both stand ~25 mm proud of the end face and get landed on: they sink 35–39 mm into the terrain in
   ≈ 40 % of limp tumbles, in falls on field_hard (E1 2 of 200 episodes, E2 3–5), and on stand-net ground starts
   (E1 −13 to −32 mm in 6–13 / 1500 episodes, E2 −23 to −33 mm in 12–25 / 1500). E2 is slightly more exposed. Recess
   them or add a bumper either way.
3. **Resolution: keep BINN 1 (100 × 100).** Learned probe: 100 px beats 50 px on field_hard and the flat suite, ties
   on holes, not separated pooled; geometric reconstruction: 100 px is 0.75–1.05 cm better on pit cells for every
   finalist. The sim is pessimistic for 50 px (full per-pixel noise is applied after binning, where real BINN 2
   averages four noisy pixels), so this is an upper bound on the real penalty — bench BINN 2's noise.
4. **Pin on the device:** UNIT = 0 (the modelled 8-bit square-root code), BINN = 1, FPS 19 (sim assumes 10–19 Hz);
   bench the far limit (decides E1 vs E2), latency, noise, and ANTIMMI with all four cameras running.
5. **What the learned probe can and cannot say:** every finalist and the C0 control carries useful terrain
   information (each beats the zero-depth and shuffled-image nets), but the learned rule does not separate S2 / S3 /
   S4 / C0 pooled — the finalists beat C0 only on field_hard. The placement ranking therefore rests on Phase B
   (visibility, clearance, floor strike) plus the geometric pit-cell result, not on the learned probe.

## The sensor in sim

DFRobot SEN0581 = Sipeed MaixSense-A010 (100 × 100 iToF, 70 × 60°, 8-bit UNIT=0 depth, ~15 Hz). Modelled as a
multi-mesh ray-caster on the real link meshes (26 targets: ground, chassis, 24 leg links) with the D4 corruption
stack (mixed pixels, scale / bias, σ0 + k·d² noise, grazing / random dropout, near / far gates, quantisation), a
per-(env, camera) capture clock with latency and drops (D3), and ±5 mm / ±2° extrinsic jitter (D7). All ranges marked
GUESS in the yaml are pre-bench; the bench program (PLAN step 6) narrows them.

Step 5 smoke (all pass): link poses exact; footpads hit; Isaac first-hit depth vs an independent CPU cast 1–4e-7 m,
first-hit class agreement 1.0000 once each leg's Hip and Femur are merged (crab.usda gives them coincident surfaces);
timing reconstructs exactly. v0 untouched: the campaign code reproduces a clean origin/main F19 student replay
bitwise (the student itself lands in one of two repeatable outcome classes run to run).

## Phase B — where can the cameras see, and could they hit something?

Candidates (+y = hardware right; mirrored on the left): S1 side face low in the rear-leg gap; S2 belly edge in the
rear-leg gap; S3 belly under the middle hip; S4 an 80 mm bracket under the middle hip; E1 / E2 bottom / top of the
end faces; C0 = v0-like outward control.

**Visibility** (Isaac, sensor on, T* suite / field_hard; rig = side pair + end pair; the last tibia column is the
CPU re-score on step-7 frames, nominal sensor, nominal angles — see "Lower-tibia re-score" below):

| rig | all 6 feet visible % (worst foot) | lower tibia %, strict rule (Isaac) | lower tibia %, own-tibia rule (CPU) | leading-face ground band % |
|---|---|---|---|---|
| R_S1_E1 | 95–97 (83–89) | 27–28 | 81 | 95–96 |
| R_S2_E1 | 99–100 (97–98) | 59–60 | 90 (94 at toe 10 / pitch 50) | 95–96 |
| R_S3_E1 | 100 (100) | 62 | 94 | 95–96 |
| R_S4_E1 | 100 (98) | 66–68 | 88 | 95–96 |
| C0 | 72–73 (15–19) | 7–8 | 74 | 84–85 |

- S1 loses the far foot when walking forwards / backwards (worst foot 57–70 %).
- Lower tibia by stance height (own-tibia rule, CPU): at 1.35 m S2 / S3 / S4 all 100 %; at 0.72 m S3 leads
  (69 % vs S2 59, S4 52 at nominal angles; 80 / 77 / 63 at their best angles). The strict rule's 1.35 m order
  (S2 31 > S3 17–19 > S4 12) was the tibia plate hiding its own centreline (shown on CPU; expected to carry to Isaac,
  not re-run).
- End mounts: E1 ≥ E2 at the sim far limit 1.5 m (95–97 vs 92–95) and far better at 1.35 m stance at that limit
  (surround band 93–95 vs 63–66); E2 better only at 0.72 m stance; tie at far ≥ 2.0 m.

**Clearance and floor strike** (vertical clearance of the camera box + 10 mm bracket; negative = sinks in, the sim
camera has no collider):

| mount | walking: legs min | field_hard incl. 5 s past 40 falls | limp drops (225 tilts) | stand-net K3 (tables + ground starts) |
|---|---|---|---|---|
| S1 | 80 mm | terrain ≥ 160.7 mm | no strike | no strike |
| S2 | 123 mm | ≥ 193.5 mm | no strike; legs ≥ 29 mm | sinks only on the 0.457 m table (outside the stand net's range); ≥ 40.8 mm over 0.635 m |
| S3 | 97 mm | ≥ 331.9 mm | no strike; legs ≥ 20 mm | sinks only on the 0.457 m table; ≥ 40.8 mm over 0.635 m |
| S4 | **20 mm** | ≥ 324.4 mm | no strike; **a limp leg touches it in 10–11 / 225** | sinks into the supported 0.635 m table (−43 mm) |
| E1 | ≥ 150 mm | sinks ≤ 36 mm in 2 / 200 eps | sinks ~35 mm in ~40 % of drops | ground starts −13 to −32 mm (6–13 / 1500 eps); ~20 mm over tables |
| E2 | ≥ 150 mm | sinks ≤ 39 mm in 3–5 / 200 eps | sinks ~36 mm in ~40 % of drops | ground starts + low table −23 to −34 mm (12–25 / 1500 eps) |

Step 10 decision (decide-record-notify): nothing fails the 10 mm walking-clearance rule; S1 is dropped on
visibility; **R_S2_E1, R_S3_E1, R_S4_E1 + C0** go to Phase C.

## Phase C — learned terrain reconstruction (paired)

All finalist rigs and C0 attached at once on the same T* / stand-net episodes (suite, field_hard, holes, hwalkstop,
hraise; 81 k samples), sensor D4 + D7 on, D3 latency omitted. Target: terrain height on 12 foot / next-foothold
rings (0.05 m grid within 0.3 m). Per rig: the student's depth backbone from scratch + a regression head, 2 seeds;
controls: zero-depth (ZERO) and shuffled images (SHUF), 2 seeds each. Held-out test episodes: 234. Rule (PLAN
step 12, pre-registered): paired per-episode difference, 95 % bootstrap CI must exclude 0 and exceed both seed
spreads.

Pre-registered amendments (LOG.md, before any test number): the pilot trainer collapsed to the flat prior
(premature early stop), so the training procedure was fixed on pilot train / val only; ZERO / SHUF were trained under
two losses and each metric uses the better one on validation; a non-learned geometric baseline was added as a
secondary analysis.

| arm | pooled ring MAE (cm) | field_hard | holes | vs ZERO (pooled D, CI95) | hazard-cell gain vs ZERO (cm; comparator = β 10 cm ZERO) |
|---|---|---|---|---|---|
| R_S2_E1 | 1.13–1.14 | 1.35–1.36 | 1.87–1.89 | +0.063 [0.040, 0.091] useful | 3.90 [3.10, 4.66] |
| R_S3_E1 | 1.14 | 1.35–1.37 | 1.91–1.93 | +0.057 [0.036, 0.081] useful | 3.95 [3.24, 4.67] |
| R_S4_E1 | 1.13–1.14 | 1.35–1.36 | 1.88–1.91 | +0.063 [0.039, 0.092] useful | 3.77 [2.93, 4.54] |
| C0 | 1.15 | 1.39–1.40 | 1.94 | +0.043 [0.026, 0.064] useful | 3.98 [3.28, 4.71] |
| ZERO / SHUF (β 2 cm, ring comparator) | 1.20 / 1.21–1.22 | 1.47 / 1.48–1.49 | 2.12 / 2.17–2.21 | — | — |
| flat prior | 1.23 | 1.52 | 2.23 | | |

- Every rig beats ZERO and SHUF pooled (useful); no rig separates from another pooled. On field_hard each finalist
  beats C0; on holes nothing separates. Flat rows: images cost ≤ 0.023 cm (nothing to reconstruct).
- Resolution: R_S3_E1, the best pooled VALIDATION ring MAE (seed-mean: S3 1.1002, S2 1.1013, S4 1.1037, C0 1.1149
  cm). 100 px beats 50 px on field_hard and suite, ties on holes, not separated pooled.
- The holes row is survivor-biased (T* falls in 89 / 100 episodes, median episode 0.37 of the schedule; it was
  information-only in step 8). It is used here because the comparison is paired per frame across rigs, but most of
  the hazard-cell gains come from it.
- Geometric baseline (secondary; test, pit cells, cm): S2 11.3, S3 11.9, S4 11.9, C0 15.3, flat 18.7; coverage of
  the ring cells 80–83 % vs C0 56 %. Paired: S2 beats S3 by 0.55 [0.13, 0.99] and S4 by 0.59 [0.19, 1.01]; every
  finalist beats C0 by 3.4–4.0; 100 px beats 50 px by 0.75–1.05 for every finalist (`probe_recon/results/`). On
  all-cell ring MAE every rig's geometric reconstruction is worse than predicting flat ground (2.4–2.8 vs 1.23 cm:
  ~2 cm open-ground ripple, ±2° mount jitter and a +1.4 cm foot-reference bias); there S4 ≈ S2 > S3 and C0 looks
  best only because it covers fewer cells.

## Follow-up: side face lowered vs belly edge (CPU sweep, `probe_cpu/height_inboard/`)

S1 (side face) and S2 (belly edge) differ in two ways: S2 is 50 mm lower and 90 mm further inboard. A CPU sweep at the
same x (rear-leg gap) separated them: side-face y 0.640 at z −0.134 (S1) / −0.159 / −0.184 / −0.209 / −0.234, and
belly height z −0.184 at y 0.640 / 0.61 / 0.58 / 0.55 (S2), 9 facings each, step-7 frames and code (the S1 / S2 anchors
reproduce step 7 exactly). The 4th corner (inboard at S1's height) is inside the chassis. Independently reviewed.

| position (toe 10 / pitch 60) | front foot / worst foot % | far (F) tibia %* | walking leg clearance | mount |
|---|---|---|---|---|
| S1 side face | 86.5 / 83.0 | 58 | 80.8 mm | flush on the side wall |
| H184: side face, 50 mm lower | 99.6 / 99.5 | 79 | 80.8 mm | ~46 mm drop plate below the side wall |
| S2 belly edge | 99.9 / 99.7 | 88 | 122.3 mm | flush on the belly |

\* Own-tibia rule (any first hit on the leg's own tibia or footpad; see the re-score below). The near M / R tibias
are 87–100 % at every position on that rule.

- **Feet: lowering is the whole effect.** The middle leg's femur and hip plate hide S1's front foot in 13 % of frames;
  50 mm lower that is 0.2 %. A side-face camera dropped to belly height matches the belly edge on the feet.
- **Lower legs: close.** The strict step-7 tibia rule scored the near tibias low because the camera sees the wide
  tibia plate's face before its centreline point; counting own-tibia hits, the mean is S1 84 %, lowered side face 90 %,
  S2 93 %. The real gap is the far (front-row) tibia, which the middle leg partly hides: 79 % vs 88 %.
- **Costs:** leg clearance depends on how far outboard the camera is, not its height — the lowered side face keeps
  S1's 81 mm (S2 122 mm). Its box bottom equals S2's, so its table margin should equal S2's (≥ 40.8 mm over the 0.635 m
  table, not rerun in Isaac). Going lower than that costs table margin about 1 mm per mm (z −0.234 would likely sink
  into that table).
## Lower-tibia re-score (CPU, `probe_cpu/tibia_rescore/`)

The campaign's lower-tibia metric samples 7 points on the distal 0.30 m of each tibia axis and counted a point only if
the first hit lay within 4 cm of it. The tibia mesh reaches 6.5 cm from its axis, so the camera often sees the tibia's
own surface just in front of the point (rejected hits sit 4.1–8.7 cm out, median 4.5 cm). The re-score counts a point
as visible when the first hit is that leg's own tibia or footpad ("own-tibia rule"; in effect a ~9 cm tolerance). It
re-casts the step-8 camera set on the step-7 frames (8928, walking + stand net), nominal sensor; the strict scores
reproduce step 7 exactly (0 of 2.6 M per-frame values differ, every rig matches). Independently reviewed.

| side mount (rig) | walking, nominal angle | walking, best angle | 0.72 m stance | 1.09 m | 1.35 m |
|---|---|---|---|---|---|
| S1 | 81 (strict 29) | 84 | 56 | 82 | 99 |
| S2 | 90 (strict 62) | 94 (toe 10 / pitch 50) | 59 (77 at t10 / p50) | 91 | 100 |
| S3 | 94 (strict 66) | 95 | 69 (80 at pitch 40) | 95 | 100 |
| S4 | 88 (strict 69) | 88 | 52 (63 at pitch 40) | 90 | 100 |
| C0 | 74 (strict 8) | — | 70 | 76 | 70 |

- The walking order is S3 > S2 > S4 (the strict order S4 > S3 > S2 reverses). S3 leads S2 by 4 points at nominal
  angles, 1.2 at their best angles; S4 trails S2 by 2–5 and S3 by 6–7, purely because its front / rear tibias leave the
  frame. S2's nominal deficit is mostly its rear tibia leaving the frame at toe 20°.
- The only real occlusion by another leg is on the far (front-row) tibia from side-face or high mounts: the same-side
  middle leg's hip / femur hides it for S1 (28–39 % of samples; 58 % vs S2's 92 % visible) and C0 (68 %); S2 3–8 %,
  S3 / S4 0. Body occlusion and near-invalid never occur. End cameras never see any lower tibia, so E1 vs E2 doesn't
  affect it.
- Geometric visibility on flat ground only (no pixel count, noise or mixed pixels). Isaac was not re-run; the Isaac
  strict numbers tracked the CPU strict numbers within 1–5 points, so the own-tibia picture is expected to carry over.

## Caveats

- Sensor ranges marked GUESS are pre-bench. Visibility numbers (step 8) omit D3 latency and D7 jitter; Phase C
  includes D7 but not D3 — omitting latency makes every rig look better against the zero-depth net (optimistic for
  "useful"), not for any one rig.
- The holes row (hazard-heavy) is survivor-biased: T* falls early on it (see Phase C).
- The S4 80 mm post is modelled as a 20 × 20 mm column; the bracket as two sampled layers.
- Hardware leg labels are still PENDING confirmation (the sim maps hardware F to sim −x).
- Linear actuators are not ray-cast in Isaac (CPU capsule model only).

## Follow-ups (not run here)

1. Train the omni student on the chosen rig (needs the 2 × 100 × 100 encoder input).
2. A policy-level comparison needs a foot-local privileged teacher (PLAN §7).
3. Bench program (PLAN step 6): range limits, noise, latency, BINN 2 noise, ANTIMMI.
4. Velocity source for student columns 13–14 (ZED kept IMU-only).
