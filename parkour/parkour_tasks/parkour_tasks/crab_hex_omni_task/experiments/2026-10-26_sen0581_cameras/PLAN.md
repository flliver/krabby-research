# Plan: 4 × SEN0581 depth cameras — sensor model and placement probe (campaign `2026-10-26_sen0581_cameras`)

> **Status: reviewed by you and audited 2026-10-26. Nothing implemented or run.**
> Evidence: `research/FACTS.md`. Every fact there was re-opened by an independent verifier, and disputed ones were settled
> by a second model. Scripts and outputs are in `research/*/`.
>
> **Audit trail** (cap 3): converged at pass 3, plus one orchestrator upgrade after it.
> - **Pass 1** (inventory, 2 premise probes, opus auditor): 3 blocking.
>   - B1: the lens column gave mounting-surface points for S4/E1/E2 → true lens coordinates; step 9 records the
>     envelope's lowest point; step 8 cross-checks the end cameras on the ground band.
>   - B2: v0-bitwise was checked on CPU only → step 5 replays one F19 student row bitwise in Isaac.
>   - B3: the 100 vs 50 px arm was confounded by backbone size → equal-parameter backbone, 50 px = 2×2 binning of
>     the cast.
>   - Evidence corrections from the probes: walking envelope, tuck wording, belly minimum 0.715 m.
> - **Pass 2** (opus + fable): 1 blocking, P2-B1: no Isaac smoke of the sensor-on timing path → step 5 adds a timing
>   and draw check.
> - **Pass 3** (opus + fable): no blocking findings. Converged.
> - **After pass 3**, I upgraded one deferred note to blocking: the travel-direction band was undefined, so step 10
>   could pick E2 over E1 on floor-strike margin alone. The band is now defined once in step 7 and used by step 10.
>   **This edit was not re-audited.**
> - **Premises:**
>   - FK from `crab.usda` reproduces F19 link positions to 0.013 mm, after a per-side knee/hip sign convention
>     (probe A).
>   - No saved F19 or stand-net row reaches the knee-fold tuck. Walking minima: S1 74, S2 120, S3 94 and S4 20.5 mm,
>     so the 10 mm reject rule removes no candidate (probe B).
>   - The reconstruction probe's power is unproven until run. The zero-depth control and the "uninformative → Phase B
>     only" rule cover it.
> - **Outside the audit:**
>   - the §6 code note on origin/main ab390e6f and eval_sha 9fe964d7, from the PR-merge session;
>   - your 2026-10-27 revision (the ZED stays as the IMU source only), which changed §0 and §8 but no step or gate.
> - **Size:** 13 steps / 3,619 words, against 13 / 3,180 reviewed. All growth is blocking fixes and the code note.
> - **Left for implementation (16 checks, not edited into the plan):**
>   1. Run the step-5 v0 replay once on unedited origin/main before steps 2–3 land, via `gate_row.sh` with the saved
>      row's manifest shape. The saved rows were written at code_sha cbaf6797, so this separates drift from campaign
>      code.
>   2. Cut the campaign branch in a git worktree, not in the shared checkout.
>   3. Step 5 timing check:
>      - force short episodes or explicit resets so 300 steps span 2 resets;
>      - clear the frame ring at reset;
>      - measure rates on logged capture times, not term reads;
>      - allow one 0.02 s step of quantisation on the age bound.
>   4. Step-5 Isaac-vs-CPU frame check:
>      - run it sensor-off (the ±1 cm bias alone exceeds 5 mm);
>      - give the CPU cast the full mesh set while Isaac uses the culled list;
>      - take poses from the registry through independent code;
>      - compare at capture time.
>   5. Cast at ≥ 2.5 m and apply the far gate in the term, so steps 7 and 8 can score all D5 far limits. Phase C runs
>      at the sim default only.
>   6. Step 7 data: use `sel_tstar` + `sel_c28000` (plus in-envelope payload rows), not the whole F19 glob. Keep the
>      walking envelope separate from stand-net rows.
>   7. FK conventions: `knee_left = -q` on USD-R legs (cam_geometry route); the R-leg Hip_Femur sign flip (direct USD
>      route); yaw pivot = child prim + localPos1.
>   8. Name the step-8 camera set (the step-7 top-k angles per mount), since the shortlist comes later at step 10.
>   9. Step 8 matched-row cross-check: pin D3/D4 to the CPU setting, so that S1's near-limit swing (7.5–22%) does not
>      trip it. Actuator capsules exist only in the CPU model.
>   10. Step 9 limp-drop grid: `terminate_episode_no_goals` cuts at 1.5 rad (86°) with no knob. Cap the grid at 85°
>       or disable the term, and log per-cell episode length.
>   11. Step 11:
>       - train the backbone from scratch, not from F19 student weights;
>       - bin the raw cast before D4, or use masked pooling;
>       - define the "next foothold" from fixed body-frame anchors, not the realised touchdown;
>       - pilot one rig net plus the zero-depth net on hole-field episodes first;
>       - check free disk (store uint8, subsample).
>   12. Hole field: check T* episode lengths on the first hole row (≈0.07 GPU-h) before counting it as a data row.
>   13. Step 12 rule:
>       - give the zero-depth net 2 seeds;
>       - state how seeds pool into the paired difference and whether "exceeds the spread" uses the point or the CI
>         bound;
>       - report per row as well as pooled, since flat rows dilute the comparison.
>   14. Step 4 age bound: allow the 0–5% drops and repeats.
>   15. Wording:
>       - the S4 row's 20.5 mm is the femur/plate floor, and its tibia reaches 0 mm only in the tuck;
>       - the §3 stand-net plate low point is ≈0.40 m with the USD plate bottom at −0.305;
>       - S0's lens is ≈y 0.645, not the face point;
>       - "2–3 finalists" in §0 vs "≤3 + control" in step 10;
>       - the end cameras' sideways 25–33% is under-body ground, and their real value is fwd/back look-ahead (face
>         zone 0.85–1.0).
>   16. Run the step-5 ms/step benchmark with no other GPU job up. Re-check the budget, since steps 8 and 11 attach
>       12–16 cameras.
>
> Routing: strong · roster ok · ceiling: opus · audit: 1 sonnet·low inventory, 2 sonnet·medium probes, 3 opus·xhigh
> auditors, 2 fable·high auditors · effort enforced per call

## 0. The ask, and what done means

**Ask (2026-10-26).** Put four DFRobot SEN0581 cameras into the omni sim with that camera's specs and dynamics, then
probe placement and angle. You named two spots:
- side cameras looking through the legs, between the two rear legs, with the feet mostly visible but often occluded;
- below the centre hip, for the best view of the lower legs.

You also asked whether a low camera could hit the floor.

**Done means:**
1. A default-off SEN0581 sensor model in the omni sim. It sees the robot's own legs and models range, timing, noise and
   invalid pixels. The v0 rig stays selectable and bitwise, so the F19 student still replays.
2. A visibility and mechanics probe on F19's real gait, ranking each mount (position, yaw, pitch) and each 4-camera rig.
   It answers the floor-strike question per mount.
3. A learned, paired reconstruction probe on the 2–3 finalist rigs: which rig's images best recover the terrain around
   the feet.
4. STOP-C: a recommendation (mounts, angles, sensor settings, bracket risks) for your pick.

**Not in this plan:**
- a policy-level comparison (per-rig students; see §7 for why it can't discriminate today);
- retraining the omni student on the new rig;
- the deploy driver.

**Settled with you (2026-10-26):**
1. "Between the two rear legs" is the gap between the M and R legs on each side, by hardware tags (sim x = +0.146).
   The FL/FR end is the physical front.
2. The ZED 2i stays, for now as the **IMU source only** (revised 2026-10-27; on 2026-10-26 it was to be removed).
   - Its orientation and angular rate feed the policy. Its depth and its visual-odometry velocity are not used.
   - The four SEN0581s are the only depth cameras, so the sim rig is unchanged.
   - The velocity columns 13–14, fed by ZED visual odometry until now, lose their deploy source (§8).
   - The probes here never feed privileged velocity to anything they score.

**Still an assumption:** the four cameras are 2 side + front + rear. Your "side cameras" implies the other two face the
ends.

## 1. The sensor (verified)

SEN0581 is a rebadged **Sipeed MaixSense-A010**: DFRobot's own datasheet is the Sipeed A010 datasheet, so Sipeed's AT
commands and protocol apply.

| item | value | note |
|---|---|---|
| depth | 100×100, 8 bit/px; BINN 2 → 50×50, 4 → 25×25 | no RGB, no IMU |
| encoding | UNIT=0: d_mm = (p/5.1)², ceiling 2.5 m, step 4.8 mm @0.15 m … 15.2 mm @1.5 m; UNIT=k: k·p mm | firmware-set |
| range | **conflict:** 0.15–1.5 m (product page, datasheet features block) vs 0.2–2.5 m (datasheet spec table, Sipeed) | the 1.5 m figure likely comes from the A075V; bench-pin |
| FOV | 70°×60° nominal (fx 71.4, fy 86.6 px); one user measured 66.6°×66.6°; per-unit `AT+COEFF?` | |
| frame rate | spec "up to 20", `AT+FPS` 1–19, **measured ≈15 Hz over USB**; 7.7 Hz with 7 s stalls when connected directly | no capture timestamp, only a 12-bit frame_id |
| accuracy | ≤1% / ≤1 cm at 90% reflectivity | no noise, multipath, latency or interference figures published |
| other | 940 nm 3 W class 1; `ANTIMMI` anti-interference −1/0/1–41; 23.25×40.70×10.5 mm, 10 g, 5 V 0.5 A; USB-C virtual serial | 4 units fit USB; UART would need 3 Mbaud each |

**What this means for the plan:**
- The legs are 1-in plywood. Edge-on, a leg spans 2–5 px at 0.4–1 m, so its silhouette is mostly mixed (flying)
  pixels.
- Leg parts closer than 0.15–0.20 m read invalid.
- The ranking below holds over the whole uncertain envelope: far 1.5–2.5 m, near 0.15–0.20 m, FOV, and radial vs planar
  depth (`research/gap_sensor_envelope`).

## 2. Names and geometry

**Leg labels are rotated 180° in the sim.** In `crab.usda`:
- the hardware F row (FL/FR) sits at sim **−x** and the R row at **+x**;
- the L legs sit at **−y**.

The labels pass unchanged from firmware to HAL to USD, so this is a pure 180° yaw, not a mirror. Every mount below is
named both ways. F19's `fwd` command walks toward +x, i.e. toward the R row.

| hardware tag | USD prim | yaw axis (sim body x, y) |
|---|---|---|
| FL / ML / RL | `Leg_FL/ML/RL` | (−0.292 / 0 / +0.292, −0.610) |
| FR / MR / RR | `Leg_FR/MR/RR` | (−0.292 / 0 / +0.292, +0.610) |

**Geometry facts the candidates rest on:**
- Body 0.711 (x) × 1.219 (y) × 0.318 (z) m.
- Hip plates are vertical, 0.127 m outboard, and reach **0.146 m below the belly** (z −0.305).
- Femur pivot at z −0.241.
- At walking height the belly is ≈0.93 m off the ground and the feet sit at |y| ≈ 0.97 m.

**Candidates.** Each is a left/right mirror pair. Side mounts sit in the hardware M–R gap (sim x = +0.146) or under the
middle hip (x = 0). Angles are the CPU optimum.

| id | your spot | lens (sim x, \|y\|, z) | aim | same-side feet in view (H 0.72 / 1.09 / 1.35) | known issues |
|---|---|---|---|---|---|
| S1 | between the rear legs, side-face low | (+0.146, 0.645, −0.134) | yaw ≈20° toward −x, pitch 60–70 | 2–3 / 3 / 3 | 22% near-invalid (7.5% at a 0.15 m near limit) when the mid leg swings toward it, and loses a foot in that pose; nearest leg in walking 74 mm (mid hip plate) |
| S2 | between the rear legs, belly edge | (+0.146, 0.55, −0.184) | yaw 10–20° toward −x, pitch 60 | 3 / 3 / 3 | nearest leg in walking 120 mm; 40 mm only in the never-reached tuck |
| S3 | below the centre hip, belly edge | (0, 0.50, −0.184) | yaw 0, pitch 60 | 3 / 3 / 3 | 3% of pixels see the mid hip plate inside 0.15 m; nearest leg in walking 94 mm; 0 mm only in the never-reached tuck |
| S4 | below the centre hip, bracket | (0, 0.573, −0.264); bracket point (0, 0.57, −0.239) | yaw 0, pitch 60 | 3 / 3 / 3 (best view, 0% near-invalid) | **20.5 mm to the mid femur and hip plate in every pose**; envelope bottom −0.270, 35 mm above the skid plane; the 80 mm drop post itself is unchecked |
| S0 | "looking through the legs", side-face mid | (+0.146, 0.61, 0) | yaw 20, pitch 70 | 2 / 3 / 3 | 29–44% of pixels are legs, the far foot is hidden at neutral yaw; kept only as the CPU reference |
| E1 | front and rear end faces, bottom | (∓0.381, 0, −0.133); face point (∓0.356, 0, −0.129) | pitch 60 | 0 (never) | ground 0.04–1.16 m ahead; first contact on pitch tip-overs past ≈64–73° |
| E2 | end faces, top | ≈25 mm proud of face point (∓0.356, 0, +0.129) | pitch 60 | 0 | ahead-zone coverage drops to 7% at tall stance unless far ≥ 2.0 m |

The lens column gives lens positions, which the registry uses. Mounting-surface points are noted where they differ.
Lens origins must sit outside the body Cube even under D7 jitter: warp does not cull back faces.

- No end camera can see a foot (the feet sit >60° off its axis).
- The v0 side placeholder (0, ±0.625, 0.10) sits on the middle hip-plate hinge and cannot be built.
- **Full ROM is not the walking envelope.** Over all T* and student rows (≈7.6 M samples), hip pitch stays within
  −26…+27° and the left-convention knee fold within ≤ 62°. The stand-net rows reach −45…+29° and ≤ 65°.
  The knee-fold "tuck" behind the 0–40 mm full-ROM clearances needs ≥ 80–85°, and **no saved F19 or stand-net row
  reaches it**. Folded starts and get-up are untested; step 9 covers them.
- **Rigs** are one side pair plus E1 or E2. A rig of four leg-view cameras with no end cameras sees only 1–11% of the
  band ahead when walking sideways, against 25–33% with end cameras. It is left out; say if you want it.

## 3. Floor strike: what the evidence says now

- **Walking or standing: no contact.**
  - On F19's recorded walking rows (T*, the student, payload up to 135 kg), the belly centre stays at least 0.71 m
    above the local ground. The lowest reading is 0.715 m, on payload-135 `field_light`.
  - At the stand net's lowest command, the belly is at 0.55 m and the plate tips at 0.37 m.
  - Omni obstacles top out at about 0.15 m.
- **Body down on flat ground: the hip plates are skids.**
  - Their tips sit 0.146 m below the belly.
  - The belly-mount envelope (S2/S3, lowest z −0.19) lies inside the tip footprint, 0.115 m above the tip plane. It
    cannot touch flat ground at any tilt below 90°.
  - S1 adds nothing below the belly.
  - S4's envelope bottom is only 0.035 m above the tip plane.
- **Exposed cases:**
  - a bump taller than ≈0.11 m (S2/S3) or ≈0.035 m (S4) between the skids while the body is down;
  - E1 on a pitch tip-over (every recorded fall is pitch-axis);
  - the stand-net table patch (0.90 × 0.70 m, |y| ≤ 0.45): S1–S4 at |y| ≥ 0.50 are outside it;
  - the folded-knee tuck (above).
- **Not measured:** anything past the 0.5 rad termination, since sim episodes stop while the body is still ≥0.76 m up.
  Step 9 measures it.

## 4. Sensor-model design (the "camera dynamics")

- **D1. Rig registry.** A new `cameras_s81.yaml` holds the spec, sources and every parameter's range. GUESS ranges are
  marked until benched.
  - `omni_student_spec` becomes rig-aware. v0 stays the default and stays bitwise.
  - A frame tripwire test asserts that the `Leg_RR` axis is at +x, +y.
- **D2. Sensor class: `MultiMeshRayCasterCamera`**, one target per visible link.
  - Link prims are the rigid bodies, so tracking works. Never target `{ENV}/Robot` or a child mesh: the 0.54.4 offset
    bug would freeze the legs.
  - Each camera's targets are culled by geometry (its 3 same-side legs plus the body and ground, about 14 meshes).
  - CamShaft cubes are excluded.
  - Footpads are `purpose=guide`. The ray caster should hit them but a renderer would not, so check at step 5.
  - TiledCamera is rejected: 768 tiles on 16 GB, and it would not render the footpads.
- **D3. Timing.**
  - Each (env, camera) runs a free capture clock at f ~ U(10, 20) Hz with a random phase.
  - Latency ~ U(0.05, 0.20) s; frames drop or repeat 0–5%.
  - The term returns the newest frame whose capture time + latency ≤ now. A phase-locked sensor subclass is needed:
    the base class lazily gives 16.7 Hz at period 0.05.
  - Encoding cadence (every 5th policy step) is unchanged.
- **D4. Per-frame corruption**, in an observation term (not `ObsTerm.noise`), in this order:
  1. mixed pixels at depth edges;
  2. per-episode scale ±1% and bias ±1 cm;
  3. noise σ = σ0 + k·d²;
  4. grazing-angle and random dropout;
  5. near gate U(0.15, 0.20) m and far gate (D5);
  6. 8-bit quantisation at the robot's UNIT.

  Output: depth plus a validity channel, with invalid set to 0. This is also the deploy contract, since no deploy
  preprocessing exists yet.
- **D5. Far limit and depth type.** Every probe scores at far 1.5 / 2.0 / 2.5 m and in radial and planar modes. The sim
  default is 1.5 m radial until the bench answers.
- **D6. Grid.** Cast native 100×100. 50×50 (BINN 2) keeps leg area but shrinks footpads from 14–31 px to 3–6 px and
  edge-on legs to under 1 px. Step 11 measures what that costs.
- **D7. Extrinsic randomisation.** A new reset event draws each axis independently in the body frame (±5 mm, ±2°). It
  does not reuse `random_camera_position`, which has a frame bug and a shared draw.

## 5. Steps

**Phase A: the sensor model in sim**

1. Write `cameras_s81.yaml` (D1–D7): the sensor table with sources, every randomisation range (GUESS until benched), the
   invalid-pixel contract, the candidate and rig registry under both naming conventions, and the frame tripwire.
   → main (opus) — the fidelity of every later step rests on these choices
   ✓ fable · high — independent check of the spec against `research/FACTS.md`
2. Implement the s81 rig:
   - multi-mesh cameras with per-link targets;
   - the phase-locked capture subclass;
   - the extrinsic reset event;
   - rig selection by a launch-env knob (v0 default).
   → opus · high — touches the shared scene, spec and env cfg; quiet failure if the targets mis-track
3. Implement the sensor-model stage in the batched image term (D3, D4), default-off, keeping
   `test_batched_preprocessing_equals_the_forward_per_env_path` bitwise.
   → opus · high — subtle timing and invalid-pixel semantics
4. CPU tests:
   - sensor-model units: gates, quantisation, delivered frame age within [L, L + 1/f], mean delivered rate f;
   - rig and frame tripwires;
   - leg-target list vs `crab.usda` prims;
   - every v0 pin unchanged.
   → sonnet · high — behaviour is pinned by steps 1–3; failures are loud
5. GPU smoke and correctness:
   - tracked link poses vs `body_pos_w` within 1 mm;
   - footpads are hit;
   - one frame per candidate vs a CPU trimesh cast of the same `crab.usda` meshes at the same joint state (median
     |Δd| ≤ 5 mm, first-hit class agreement ≥ 99% off edges);
   - ms per policy step at 192 envs for 100×100 vs 50×50 and 14 vs 26 meshes. Recorded, not gated.
   - v0 bitwise in Isaac: replay one recorded F19 student eval row on v0, with the same manifest shape and seed and the
     knobs set in the launch env. Every episode must match the saved raw npz bitwise (≈0.1 GPU-h). This is the only
     Isaac check of done-criterion 1.
   - Sensor-on timing in Isaac: run the s81 rig with the sensor model on for ≈300 steps spanning at least 2 resets.
     Log per-(env, camera) capture times, delivered frame ages and per-episode draws, and require:
     - each env's delivered rate matches its drawn f, not 16.7 Hz everywhere;
     - phases are spread over the period;
     - ages fall within [L, L + 1/f], allowing the 0–5% drops and repeats;
     - draws refresh at each reset.

     This is the only Isaac check of D3/D4 before steps 8 and 11 rely on them.

   Any mismatch stops the campaign for debugging.
   → opus · high — the first Isaac run of new sensor code
6. **Bench program, in parallel and not blocking steps 7–12**, ordered by impact on placement:
   1. near-limit and close-object stray light with plywood at 3–30 cm (decides S3 and S4);
   2. mixed pixels at 25 mm and 127 mm plywood edges over the floor;
   3. fps, jitter and latency of four units on the robot computer (encoder-truth swing);
   4. what invalid, below-near and 1.5–2.5 m returns read as, and radial vs planar;
   5. interference between four units across `ANTIMMI` modes;
   6. `AT+COEFF?` intrinsics per unit.
   → you — needs the cameras and the robot computer

**Phase B: visibility and mechanics probe**

7. CPU gait-replay probe:
   - Replay F19 rollouts through forward kinematics (FK) from the joint angles (`parkour/outputs/omni_plan/task4/F19/lr/*`
     plus the stand-net rows). First check the FK against the saved `body_pos_w` (max error ≤ 5 mm; unify the left/right
     knee sign).
   - Score S0–S4 × yaw/pitch sweeps and E1/E2, per command category and stance-height bin:
     - per-foot visible / occluded / near-invalid fractions over the gait cycle;
     - lower-tibia visibility;
     - clean vs mixed leg pixels at 100 and 50 px;
     - travel-direction ground band, defined once here: the share of the face zone 0.14–0.84 m ahead of the leading
       body face (|y| ≤ 0.6) that is in view, valid and unoccluded, per far limit (`cam_geometry` `cov_front`).
       Steps 8 and 10 use this definition;
     - foot-ring ground coverage;
     - clearance over the walking envelope and over the full ROM;
     - the D5 envelope.
   - Then score the rigs.
   → opus · high — extends the verified `research/geometry` model; mistakes would mis-rank quietly
8. Isaac candidate-camera probe:
   - One Play run per row, with all shortlisted cameras attached at once (same trajectories, paired), sensor model on.
     T* rows: flat suite, `field_hard`, a hole field (`KRABBY_FIELD_KINDS 0:0:1`, `SIZE_SCALE 0.6`, `DIFF 4:6`, walled
     edges). Stand-net rows: `hwalkstop` and `hraise`.
   - Adds obstacles in view and the real sensor.
   - Cross-check against step 7 on matched rows, else investigate:
     - per-foot visible fraction within ±0.05;
     - for the end cameras, which see no feet, travel-direction ground-band coverage within ±0.05.
   → opus · high — needs the Isaac launch discipline below
9. Floor-strike probe:
   - T* `field_hard` with `crab_failure` off for 5 s past the trigger;
   - a limp drop (drives off) over a roll/pitch grid up to 90°;
   - the stand-net table and ground get-up cells.

   Per candidate, record the clearance of the camera envelope's lowest point (box plus bracket, not the lens point)
   to the terrain directly below, and its minimum distance to the
   legs. Telemetry only, no new collider.
   → opus · high — answers your "could it bang the floor?"
10. Shortlist (decide-record-notify):
    - Reject a mount only if a leg comes within 10 mm of it inside the walking envelope.
    - Rank side mounts on same-side feet and lower-tibia visibility, then clearance and floor-strike margin.
    - End mounts see no feet, so rank E1 vs E2 on the travel-direction ground band over the D5 far envelope, then
      floor-strike margin. STOP-C presents this choice as depending on the benched far limit.
    - Carry ≤3 finalist rigs forward, plus a control rig: v0-like outward poses moved off the hinge, with the s81 sensor.
    → main (opus) — a ranking call over the whole table

**Phase C: learned reconstruction probe (paired)**

11. Collect paired data and train reconstruction nets:
    - **Data:** one Isaac run per row (flat, `field_hard`, hole field) at walking and stand-net heights. All finalist
      and control cameras are attached at once with the sensor model on.
    - **Ground truth:**
      - primary: foot-ring height patches (≤0.05 m spacing within 0.3 m of each foot and of its projected next
        foothold), from a privileged ray-cast;
      - secondary: the 108-cell scan.
    - **Training:** per rig, the student's depth backbone plus a small head on 4 images and proprio, 2 seeds, with
      held-out episodes. Proprio excludes the privileged velocity columns 13–14, since ZED visual odometry is not used. Also a
      zero-depth control net, and 100×100 vs 50×50 for the best rig.
    - **The resolution arm must compare resolution only:** both inputs use the same backbone with an adaptive pool
      to a fixed feature grid (equal parameter count), and the 50×50 input is a 2×2 binning of the 100×100 cast.
    → opus · high — the learned comparison the recommendation leans on
12. STOP-C read-out:
    - Rig X beats rig Y when the paired per-episode difference in foot-ring MAE has a 95% bootstrap CI that excludes 0
      and exceeds both rigs' seed-to-seed spread.
    - A rig counts as useful only if it beats the zero-depth net by the same rule.
    - If no rig is useful, the probe is uninformative and the recommendation rests on Phase B.

    Write the recommendation: mounts, angles, bracket and floor-strike notes, and UNIT/BINN/FPS/ANTIMMI to pin.
    → main (opus) — the synthesis you act on
    ✓ fable · high — independent check against the probe outputs before it reaches you
13. Close: `REPORT.md`, final `cameras_s81.yaml`, CHANGELOG; commit locally, no push.
    → sonnet · medium — docs from finished results

## 6. Budget and operations

- **GPU:** ≈8–12 GPU-h on the RTX 5080.
  - step 5: ≈1 h;
  - step 8: ≈2 h;
  - step 9: ≈0.5 h;
  - step 11: ≈2–3 h of data plus ≈3–4 h of training.
- **Wall clock:** about 2 days, most of it implementation.
- **Isaac launches:**
  - set every knob in the launch env before Kit starts (writing the env after startup flips evals);
  - one detached serial queue with a log-sentinel watcher, never `pgrep -f`;
  - memory-capped `systemd-run`;
  - videos only through `play_stream_video.py`.
- **Code:**
  - Implement on a campaign branch cut from origin/main (ab390e6f, which has PR #10 and #11), not on local `main`.
  - PR #11 moved eval_sha 7c1358df → 9fe964d7, so eval drivers resumed against older stamps need
    `--accept-eval-change`.
  - New campaign lock; the Task 4 lock stays historical. Hash-pinned files are edited at today's milestone boundary,
    and the new hashes are accepted once.
  - Commit only this campaign's files; other sessions share the tree.
- **Decision points:** notify at STOP-C. Step 10 is decide-record-notify.

## 7. Why there are no per-rig student runs here

The student imitates T*'s actions. T*'s only terrain input is a 108-cell, 0.3 m height scan. On 36 k replayed states:
- a 10 cm single-cell bump moves the action by 0.002–0.010;
- the converged student's residual is 0.60;
- the actor's "scan" slice also carries proprio and the body mass (`num_prop` 75 vs 89).

No current omni row depends on perception either: in C4.7, depth scored 0.830 and zeroed depth 0.815. Per-rig students
would rank layouts on noise. Testing "the lower legs matter" at policy level needs two things:
- a teacher with foot-local privileged terrain;
- a foot-scale hazard row (the hole field above), with a demonstrated scan-vs-blind gap.

That is a follow-up campaign of ≥50 GPU-h, not part of this plan.

## 8. Out of scope: follow-ups noticed

1. A policy-level comparison: a foot-local teacher (fix the 75-vs-89 slice in the same rebuild) and per-rig students.
2. Retraining the omni student on the chosen rig.
3. Deploy:
   - a SEN0581 USB-serial HAL driver;
   - the HAL zeroes depth when rgb is None;
   - the catalog depth shape and stale catalog poses;
   - **Velocity:** with the ZED used for its IMU only, columns 13–14 (true body velocity, fed by ZED visual odometry
     until now) have no deploy source. The options are a velocity estimator, or a student retrained without them
     (DESIGN D2 lists that diagnostic). The HAL's ZED tracking-velocity path should be switched off to match.
   - **Heading:** the facing error (columns 6–7) needs a world yaw, and the yaw from an IMU alone drifts. Check the
     drift budget, and whether the ZED's own orientation output is acceptable.
   - **Frame:** the HAL base frame is ZED-anchored and x-forward, while the `crab.usda` policy frame has +x toward the
     R row: a 180° yaw that nothing rotates today. The ZED mount transform must map its IMU into the policy frame.
4. Left out (say if you want them): a nadir belly camera (the only mount that covers the 12 under-body scan cells), and
   the 4-leg-view rig.

## 9. Questions for you

Answered 2026-10-26; see §0, "Settled with you".

---

Routing: strong · roster ok (opus = Opus 5.5, Claude Code 2.1.280) · planned on opus · ceiling: opus · 7× opus·high, 1× sonnet·high, 1× sonnet·medium, 3× main, 2× fable·high check, 1× you, fable retry on 2 fails
Effort enforcement: prompt-level (no effort-tier agents set up; Workflow stages set effort per call)
