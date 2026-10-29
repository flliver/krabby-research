# Construction-site teacher: richer terrain, perception that matters, soft ground later

> **Audit trail.** Three passes (cap 3).
> - Pass 1: inventory, five premise probes, number check, two opus·xhigh auditors. 14 blocking findings, all fixed.
> - Pass 2: opus·xhigh plus an independent fable·high auditor. 13 blocking findings, all fixed.
> - Pass 3: same pair. 4 blocking findings, fixed with narrow restatements and stop-and-ask points. These pass-3
>   fixes were **not re-audited** (the cap was reached).
> - Your decisions from the passes are in Settled (5–10).
> - Size: 11 steps, ~4,200 words against ~2,700 at first review. The growth is blocking fixes and your answers.
> - Deferred items are listed at the end, under "Left for implementation".

## Context

The robot will work on construction sites, so the omni teacher must handle walls, tool chests, tables,
holes, ledges, rubble and, ideally, soft ground. The teacher of record T* (F19 p3b, `model_25992`) cannot be the
base for that as is:

- **Its training obstacles are tiny.** 3–9 cm bars, slabs and pits (heights 0.02 + 0.06·d, `DIFF 0.20:1.0`). This
  is below what a statically stable hexapod handles blind, so PPO never had to read the scan.
- **It barely uses its scan.**
  - A 10 cm bump moves its actions by only 0.002–0.010.
  - A perfect-scan teacher (S1, in 1000-iteration pilots) scored the same as a blind student on every row.
  - The new camera student scored the same as its zero-depth control (−0.007, SE 0.025).
  - It fails real holes: completion 0.11, 89 / 100 falls.
- **Its scan is coarse and blind to drops.** 9 × 12 rays at 0.3 m (3–6× coarser than every published perceptive
  teacher). Look-ahead beyond the leading toe is about 0.6 m walking forward but only 0.33–0.36 m walking backward or
  sideways. Pits deeper than about 0.21 m saturate the reading: still visible, but their depth is ambiguous.
- **Two observation bugs** (both confirmed in code):
  - (a) the network slices 75 / 132 against the true 89 + 108 layout, so actions, contacts, velocity and mass leak
    into the "scan" encoder and the history is misaligned;
  - (b) the mass column is clipped at ±100 against a 158.76 kg body, so payload mass is invisible to the teacher.
- **Narrow physics randomization.** Effective foot friction never goes below 0.8 (hardware plywood feet: 0.45 /
  0.35). Latency is a fixed one-step delay. There is no latency, motor or observation-noise randomization, and no
  soft ground.

The **literature review** (verified: 14 / 14 claims hold, 90 references) is drafted at
`/home/nickmagus/.claude/plans/resilient-mixing-puffin-agent-afd3da2c54074134e.md`. Step 0 files it as
`crab_hex_omni_task/experiments/lit-review-construction-terrain-dr.md`. Its main points:

- **Hazard type matters, not breadth.** Only hazards that break blind support force perception: pits and gaps wider
  than a stride, step-ups above blind swing height, foot-scale clutter. Each needs its own curriculum column.
  "Much more randomization" on its own (Diversity-Only) failed in the literature.
- **Hazards must span the path.** Velocity tracking lets a policy dodge or bump-and-retry. Hazards must be laid out
  so they cannot be walked around (rings or lanes).
- **The scan must be finer and reach beyond each foot.** About 0.1 m pitch plus per-foot patches. Keep the
  teacher's scan clean; map noise belongs to the student.
- **Avoiding holes needs its own incentive.** A foot-over-void penalty, starting shallow (soft dynamics), and a
  termination on hard impacts.
- **Measure perception use directly.** Scan-ablated twins and gradient attribution on rows where perception
  matters, not a bump probe.
- **Size randomization to the site.** Friction floor 0.1–0.3. 0–180 kg of payload on 135 kg is outside every
  published envelope.
- **Soft ground is a robustness lever, not a perception lever.** It runs at RL scale as a per-foot force model
  (GM-Loco pattern, 4096 envs in Isaac Lab). Add it late as a fine-tune. MPM / Chrono only for calibration.

**Goal of this campaign (phase 1).** Deliver a teacher that:

1. clearly beats T* on construction hazards;
2. measurably depends on its terrain perception;
3. does not regress on T*'s rows or payload.

That teacher is the prerequisite for a camera student that uses its cameras, and the base for soft ground and
objects (later phases).

Campaign dir: `crab_hex_omni_task/experiments/2026-10-28_site_teacher/`. Code is default-off; commits are local;
nothing is pushed.

Routing: ceiling opus; fable runs only as the checking role on keystone steps; roster ok.

## Settled (user, 2026-10-28)

1. Route: warm-start pilot, then a from-scratch rebuild on observation layout v2.
2. Soft ground is a later phase (P2); layout v2 reserves its channels now.
3. Payload stays 0–180 kg and becomes visible to the teacher.
4. Audit before running, up to 3 passes.
5. GPU cap 60 h (raised from 55 after itemisation), with at most one remedy iteration; reaching the cap means
   stop, record, ask.
6. History length of the rebuild is decided at STOP 1 by a pre-registered rule from the pilot (step 7). The
   short-history branch changes only the history encoder's input, to 3 frames; the privileged latent, the estimator
   and the eval path stay as T*'s.
7. Acceptance needs a second training seed: seed B re-runs the site stage onward and must pass too.
8. Walls are in phase 1 with "don't crash" behaviour. When getting around a blocker would need a large velocity
   deviation, stopping is acceptable. Pathfinding is a separate control layer, later.
9. Gate e's absolute crash line: a crash in ≤ 10 % of blocker-row episodes.
10. If the site stage misses the inherited line field_hard ≥ 0.635: the one +3000-iteration extension, then HALT.

Standing rules:
- decide, record, notify at stop points; pause only to push, delete or bake;
- never push;
- one Isaac process at a time, through a detached queue.

## Design decisions

- **Hazards are height-field kinds, one curriculum column each, all real-metre ranges.** Leg-scale geometry:
  - forced-crossing layouts (rings or lanes around the spawn pad);
  - vertical risers;
  - roughness capped at 1–3 cm;
  - a per-pixel kind / material raster kept for later soft ground and friction classes.
- **Walls, tables and tool chests are "blockers": height-field solids in phase 1.** Under a 2.5-D scan the body
  cannot pass under a 0.75–0.95 m table top anyway.
  - **Behaviour:** don't crash; stopping is acceptable.
  - **Training:** when the commanded path is blocked, the velocity-tracking target drops to zero, so stopping is
    not penalised, and non-foot contact with a blocker is penalised.
  - **Gate:** crash rate and falls, never completion.
  - **Later:** table legs, overhangs and movable objects, using separate prims plus `MultiMeshRayCaster`.
- **New observation layout v2, so the teacher is trained from scratch.** It is final, so later phases can warm
  start from it:
  - blocks declared per section (fixes bug a);
  - normalised mass (fixes bug b);
  - a finer, symmetric scan;
  - foot-local patches;
  - reserved privileged channels: per-foot friction, payload, latency and soil (zero until used).

  A cheap warm-start pilot on the old layout de-risks the new terrain and curriculum first.
- **Physics randomization sized to the site:**
  - effective foot–ground friction about 0.25–1.25. This needs the ground's combine mode switched from `average`
    (default) to `multiply`, and a smoke test that reads the realised values back;
  - restitution 0–0.5;
  - per-env latency 0–2 steps;
  - proprioceptive noise;
  - rod / motor ±10–20 %.

  Payload stays 0–180 kg (the T* comparison) but becomes visible to the teacher.

## Steps

0. **Set up the campaign.**
   - Create the dir with PLAN.md (this plan) and a CHARTER log.
   - Copy the review verbatim into the repo.
   - Record the review in memory.

   → haiku · low — copy and file.
1. **Measurement tooling (CPU, default off).**
   - **Read-out:** `scripts/readout.py`, modelled on `2026-10-27_s81_student/scripts/readout.py` and validated on
     F19 rows to 1e-12. It reuses `tools/pipeline/thresholds.py` (`field_episodes`, `paired_completion_se`) and
     `select_student.completion_pairs`.
   - **Teacher scan-ablation knob** `KRABBY_OMNI_SCAN_ABLATE = off | flat | zero | freeze`, in the omni obs term.
     It touches the terrain columns only.
     - **`flat` is the gate mode:** each layout's own flat-ground reading at the current stance height, applied to
       every terrain column, v2's foot patches included.
     - `zero` and `freeze` are report-only.
     - The **scan saliency** for gate d and STOP 1 is gradient magnitude on the eval forward (estimator-written
       priv_explicit, `hist_encoding=True`): Σ |∂a/∂scan|, with the terrain columns as the scan group (Lee et al.
       Eq. 9).
     - Integrated-gradient group shares are report-only. They use a full reference baseline (flat scan, per-group
       dataset means elsewhere) and the true layout columns (89 | 108 | 9 | 53 | 890 for T*), never the network
       slices.
   - **Observation-bank recorder:** a runpy wrapper around the unmodified harness, as `probe_isaac/s81_probe8.py`.
   - **CPU probes:**
     - integrated-gradient shares (scan / proprio / history / latent / privileged), per row and gait phase;
     - action change under a flat counterfactual on hazard states;
     - fall attribution from raw npz `terrain_z`.

   → opus · high — these produce the decisive numbers.
2. **Site terrain generator.** New `site` geometry in `parkour_isaaclab/terrains/omni/`:
   - pure layout functions beside `omni_terrains.field_layout`, reusing `_dilate_square`, `_oriented_box_mask`,
     `riser_field` and `parkour_field_to_mesh_xy`;
   - new cfgs in `omni_terrains_cfg.py`, plus `config/omni_site.py`;
   - knobs in `mdp/omni_terrain_knobs.py`;
   - CPU tests: golden field / ring outputs unchanged, and every ray from the pad crosses the hazard.

   One column per kind, each with its own d → metres ladder:

   | Kind | Range (from d = 0 to d = 1) | Notes |
   |---|---|---|
   | pits (scatter) | side 0.3 → 0.7 m, depth 0.10 → 0.40 m | |
   | trench / moat ring spanning the path | width 0.15 → 0.45 m, depth 0.10 → 0.45 m | |
   | ledge down (raised pad) | 0.05 → 0.35 m | |
   | ledge up (sunken pad) | 0.05 → 0.30 m | |
   | terraces | risers 0.05 → 0.20 m | |
   | rails / pipes / sleepers (snags) | 0.03 → 0.20 m | |
   | low straddle objects | 0.15 → 0.70 m | |
   | blockers: chests, job boxes, tables | 0.6 → 1.2 m | |
   | blockers: wall segments (formwork, barriers) | 0.8 → 2.0 m tall, 1–4 m long | |
   | rubble / stepfield | 0.05 → 0.25 m | |
   | ramps | 5 → 20° | capped by friction |
   | flat | — | |
   | legacy field | — | background, about 20 % |

   Plant limits: drops are capped at 0.35 m and rises at 0.30 m until a CPU forward-kinematics reach check
   confirms them.

   → opus · high — geometry the result rests on.
3. **Curriculum** (`mdp/omni_exposure.py` `promotion_mask`, `mdp/omni_parkour_event.py`):
   - per-kind levels and telemetry;
   - fall-aware promotion: up = ratio > 0.7 ∧ not failed ∧ crossed; down = ratio < 0.4 ∨ failed;
   - loop-back at the top level;
   - lenient pit demotion;
   - kinds start at levels 0–2;
   - **blockers** promote on "not failed and no crash" (gate e's crash criterion), with no "crossed" term. They are
     exempt from the STOP 1 stall rule and the extension slope rule. Their layouts are segments or lanes, never a
     closed ring around the pad.

   → opus · medium.
4. **Hole-avoidance incentive** (default-off reward terms):
   - a contact-gated foot-over-void penalty. "Void" means a foot in contact on a pit or trench interior cell of the
     per-pixel kind raster, plus BeamDojo's sole-overhang test at rims. Legitimate descents (ledges, terraces,
     rubble) are never penalised, and the offline replay includes a ledge-descent case from step 6's site-row npz;
   - a foot-near-edge penalty (5 cm);
   - pitch / roll impact termination for hard falls;
   - **blocked-path tracking slack:** when a blocker lies within about 0.6 m beyond the leg envelope along the
     commanded direction (computed from the height field, privileged), the reward's tracking target in that
     direction goes to 0. The command itself and the promotion integrals are unchanged;
   - a penalty on non-foot contact with blockers.

   Replay them offline on saved healthy and degenerate npz first (the repo rule).

   → opus · medium.
5. **Observation layout v2 + site physics DR** (from-scratch only; legacy checkpoints still load):
   - **Slicing:** network blocks are read from declared obs blocks with an assert on the sum
     (`crab_hex_forward_task/config/crab_hex/agents/crab_hex_rl_cfg.py`, `scripts/rsl_rl/modules/actor_critic_with_encoder.py`).
   - **Mass:** column = (m − 158.76) / 100.
   - **Scan:** symmetric, 0.15 m pitch, about ±1.6 × ±2.2 m, re-centred so flat ground reads about 0, clip about
     ±1 m (`crab_hex_omni_scene_cfg.py`).
   - **Foot-local patches:** 6 × 5×5 at 0.08 m from the cached height field (`omni_clearance.terrain_height_under`).
   - **Reserved channels:** per-foot μ_eff, payload, latency, soil.
   - **Mirror:** permutation updated, with involution tests (`crab_hex_omni_mirror.py`).
   - **DR knobs:**
     - foot-shape friction U(0.25, 1.25) with μd = μs·U(0.7, 1), restitution U(0, 0.5);
     - ground combine mode `multiply` (knob, default `average`), so effective μ equals the foot draw;
     - a smoke test reads back the realised per-foot effective μ and restitution ranges, and the μ_eff channel holds
       that combined value;
     - site DR applies from the site stage onward. s1–c6x keep F19's DR, so the v1.2 stage floors stay calibrated;
     - per-env action delay 0–2 steps (`parkour_actions.py`);
     - proprioceptive noise;
     - rod speed and cam effort ×U(0.8, 1.2).

   → opus · high — the network the result rests on.
   ✓ fable · high — independent review of steps 2–5 (layout, mirror, default-off neutrality, terrain geometry).
6. **Step-0 measurement on the GPU** (≈ 6–8 GPU-h). Neutrality first:
   - T* field_hard@1 with every knob unset, against the saved row: T*'s Student-Play `--policy-role teacher` es1,
     `T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09`. Bitwise equality is required.
   - If not bitwise: run ≥ 2 same-day launches at the old code_sha. Re-anchor only if the new-code row matches one
     of those classes; otherwise HALT and find the leak.

   Then T* and T*-ablated at env seeds 1–2 on the site rows (experiment manifest `manifests/scenarios_site.yaml`,
   outside eval_sha) and on field_hard. Record observation banks, then the CPU probes.

   **STOP 0** (decide, record, notify). Freeze ≤ 3 primary rows and every line in `thresholds_site_v1.json`. A row
   qualifies only if all of these hold:
   - T* pooled completion ≤ 0.60 (n = 200);
   - **falls are hazard-caused:** the fall-window hazard rate minus the same row's completed-episode window rate is
     ≥ 0.70, with that base rate ≤ 0.10. The per-kind rule is frozen before T*'s site rows are read: foot over void
     for pits, trenches and ledges; body or leg contact for snags. On holes, T* already has 86 of 89 falls with a
     foot over a hole, against a 2.1 % base rate;
   - **the kind is traversable:** inside the forward-kinematics envelope, gap width included; not a blocker
     (blockers have their own gate); not a kind the review calls blind-traversable (ramps);
   - the hazard is scan-visible;
   - T*'s `flat`-mode ablation gap has been measured.

   HALT if no row qualifies.

   → opus · high.
7. **Pilot** (≈ 3 GPU-h):
   - warm start from T* on the site mix (old layout), about 2000 iterations;
   - check rows for the pilot and its scan-ablated twin, field_hard and the suite.

   **STOP 1**:
   - continue if any of: primary-row gain ≥ 0.10, ablation gap ≥ 0.10, or scan-saliency contrast ≥ 2 × T*'s;
   - re-plan if all three are below half of those thresholds, or if field_hard falls below T* − 0.10;
   - also stop on a stalled kind: still in the bottom 20 % of levels after 2000 iterations with obstacle tracking
     ratio < 0.4;
   - **blockers:** the pilot trains with the blocker column and the step-4 blocker terms on. STOP 1 reads its
     blocker-row crash rate (gate e's recorder, es1) against T*'s. If it is not lower by ≥ 0.10, stop and ask
     before step 8.

   **Re-price before step 8.** From the measured v2 s/it (50-iteration smoke) and step 6's measured row cost with
   recorders, project steps 8–9 and seed B. If the projection exceeds the 60 h cap, stop and ask, naming the trims:
   the es3–4 confirmation rows, the six site-DR report rows, the +3000 extension.

   **History rule (settled 6), pre-registered:**
   - The rule reads only primary rows whose hazard the old scan resolves: depth ≤ 0.21 m, side ≥ 0.3 m.
   - If on those rows the pilot's gain is ≥ 0.10 and the upper bound of its `flat` ablation gap's CI is < 0.10,
     the rebuild uses a short history (branch defined in Settled).
   - Otherwise, including when no row qualifies, it keeps T*'s 10-frame history.

   → main.
8. **From-scratch teacher chain on layout v2** (≈ 20–22 GPU-h with rows; F19's own s1 → p3b cost 18.8).
   - F19's chain, run through `pipeline.py` with a new spec file in the campaign dir. It has its own lock; p3a / p3b
     take `overlay_from` the site stage; the site-stage extension is declared in the spec before lock. Stages:
     s1 6000 → c4 1500 → c5 1500 → c6 2000 →
     c6x 4000 → site stage 8000 (replaces p2a; flat 0.2, legacy field 0.2, hazards 0.6) → p3a 3000 → p3b 3000.
   - Stage gates are F19's v1.2, unchanged. The stage rows of the site, p3a and p3b stages, including the payload
     level rows, strip the site-DR and impact-termination keys (`TP_STRIP_KEYS`). Their lines and max_stable are
     then read under the DR they were calibrated in.
   - Extend the site stage by 3000 iterations once, if per-kind level slopes are still rising or the inherited line
     field_hard ≥ 0.635 is missed (settled 10; a miss after the extension is a HALT).
   - **Seed B (settled 7):** the site stage onward (site → p3a → p3b) re-run at a second training seed, resumed from
     seed A's c6x checkpoint. ≈ 15–17 GPU-h with its replication rows. It launches only after seed A's es1–2 gate
     read and es3–4 confirmation pass a, b, c and e; otherwise the decision rows HALT without it.

   → main.
9. **Gate read** (≈ 8–10 GPU-h). The gates below, paired on env_index against T* at the same code_sha, in the eval
   environment defined under Gates:
   - first on env seeds 1–2;
   - then a held-out confirmation on env seeds 3–4 (never read before);
   - one eval relaunch per primary row and of field_hard es1, as a process-state class check (never a training
     relaunch: same-seed training replays bitwise).

   → opus · high — the verdict.
10. **Close.** REPORT, CHANGELOG and LOG; memory; local commit; no push. → sonnet · medium.

## Gates (frozen at STOP 0, before any new-teacher number)

**One eval environment for every paired row** (STOP 0, STOP 1 and the gates):
- both teachers run in one task build: Student-Play with `--policy-role teacher`, as T*'s saved rows;
- one physics and termination environment: T*'s nominal DR. Site DR, the impact termination, and the reward and
  curriculum knobs are stripped (`TP_STRIP_KEYS`, recorded in `tp_row.json`);
- only the observation-layout knobs differ;
- the new teacher also gets a report-only row under site DR on each primary kind.

| Gate | Rows (n) | Pass line |
|---|---|---|
| a. no regression | field_hard es1–4 (400); field_light, ring_obst, field_turn es1–2 | new ≥ T* − max(0.05, 2·SE_diff) |
| a. no regression | suite 0 kg | per trained translate category, track_err = \|r_new − 1\| − \|r_T* − 1\| ≤ max(R, 3·SE_diff), drift term 0. `zero_kg_judge` stays the p3a / p3b stage gate, judged against the site stage |
| a. no regression | side22 | FAST/FAST |
| a. no regression | payload | max_stable ≥ 135 kg |
| e. blockers | walls, chests and tables row, es1–2 | Completion is not gated (stopping is acceptable). Crash-episode rate (non-foot contact with a blocker above a force threshold frozen at STOP 0; recorder from the kind raster plus horizontal force, excluding fall-time ground contact) ≤ T* + max(0.04, 2·SE) and ≤ the absolute line in Settled. Falls ≤ T* + max(0.05, 2·SE) |
| b. gain | primary rows es1–2 (200 each) | pooled new − T* ≥ max(0.20, 3·SE), CI lower bound ≥ 0.10; each row ≥ 0.10. Co-gate, so a gain cannot come from refusing to move: translate tracking ratio on those rows ≥ a line frozen at STOP 0 from T*'s completed-episode median on the same rows, minus a margin |
| c. perception dependence | primary rows, es1 and es2 separately, `flat` mode | new − new-ablated pooled ≥ 0.20 (CI lower bound ≥ 0.10), each seed ≥ 0.15, and ≥ T*'s gap + 0.20. Validity control: T*'s gap on suite and field_light ≤ 0.05, checked at STOP 0 before any new-teacher number; for the new teacher, the suite gap ≤ 0.05 only. A new-teacher field_light drop is read under gate a |
| d. responsiveness | observation banks | within-network scan-saliency contrast: Σ\|∂a/∂scan\| on hazard states ÷ the same on phase-matched states with no hazard in the scan window, on the eval forward; ≥ 2 × T*'s contrast. Sets the "terrain-responsive" label; required before any student |
| confirmation | primary rows es3–4 (seed A) | b and c each ≥ 0.15, CI lower bound > 0.05 |
| replication | seed B: primary rows, field_hard and suite, es1–2 | b, c, e and a's field_hard / suite lines pass for seed B too |

**Decision rules.**

| Outcome | Reading | Action |
|---|---|---|
| a ∧ b ∧ c ∧ d ∧ e, confirmed and replicated | terrain-responsive teacher | accept seed A as the head |
| seed B fails a gate seed A passes | the result does not replicate | not accepted; HALT, the user decides |
| e fails (others pass) | crashes into blockers | not accepted as the head; HALT, the user decides |
| c's new-teacher suite validity fails at step 9 | ablation unusable on the new layout | HALT, the user decides; never re-specify after new-teacher numbers |
| a ∧ b ∧ c, but d fails | gain teacher whose perception use is unconfirmed | accept without the "terrain-responsive" label; ask before any student |
| a ∧ b, but c fails | the gain came from a blind strategy | diagnose on CPU, then stop and ask: the one remedy (speed floor or position targets on hazard tiles) would cross the cap. If the remedy runs and c still fails: deliver as a robustness teacher and stop |
| b fails | no gain over T* | not accepted; CPU diagnosis; record; HALT, the user decides |
| b ∧ c, but a fails | regression on T*'s rows | HALT; the user decides |
| confirmation (es3–4) fails | the es1–2 result does not hold | not accepted; HALT, the user decides |

Every "accept" row also requires e, the es3–4 confirmation and seed-B replication. Differences of 0.04 or less are
never read as effects.

## Budget

| Item | GPU-h |
|---|---|
| Step 6, measurement | 6–8 |
| Step 7, pilot | 3 |
| Step 8, teacher chain + stage rows | 20–22 |
| Step 9, gate read (≈ 60 rows; the site-DR report-only pairs are new teacher on primary kinds only, ≈ 6 rows) | 8–10 |
| Seed B (site stage onward + ≈ 20 replication rows) | 15–17 |
| **Phase 1 total** | **≈ 52–60** |

Cap 60 GPU-h (settled 5). F19's teacher-only chain cost 18.8 GPU-h; the 47.3 includes its student and stand runs.
A remedy iteration (≈ 12–15 GPU-h) would cross the cap, so if the decision rules call for one: stop, record, ask. Rows run at about 0.12 GPU-h each. One Isaac
process at a time, through a detached queue, `gate_row.sh` / `distill.sh`, and the flock gate.

## Later phases (not run; planned when phase 1 closes)

- **P2. Soft ground and ground friction.**
  - A per-foot soil force model (Hunt-Crossley / Bekker law, GM-Loco / MILD pattern) as a substep hook:
    `parkour_manager_based_rl_env.py`, with contact-sensor injection and lowered soft colliders under a nominal
    ray-cast mesh.
  - Soil classes from firm fill to mud: k about 4–100 kN/m per foot; sinkage 1–25 cm, capped by a hardpan.
  - Low-friction ground classes (steel plate, sheeting) at μ down to about 0.1.
  - Privileged sinkage / stiffness channels (already reserved in v2).
  - A ramped soft fraction, fine-tuned from the phase-1 teacher.
  - Smoke tests S1–S3 before training.
  - MPM or Chrono SCM offline, for calibration only.
  - Needs hardware numbers first: toe friction on site surfaces, and toe sinkage at 750–1340 N. Note that the bare
    toe exerts about 2.8 × the sim pad's pressure.
- **P3. Objects and 3-D clutter.** Table legs and overhangs (MESH or prims + `MultiMeshRayCaster`); narrow
  passages; one rocking / sliding support per env. Free debris only after a bodies-per-env throughput smoke.
  Routing around blockers belongs to the separate pathfinding layer.
- **P4. Camera student on the new teacher.** The SEN0581 / ZED rig, with student-side map error (nominal / offset
  / no-data 60 / 30 / 10). Camera-use gate: student − zero-depth ≥ 0.10.

## Verification

- **CPU:**
  - unit tests in `tests/unit/` (golden terrain unchanged, knobs default off, promotion truth table, layout-v2
    sums, mirror involution, reward replay);
  - the read-out reproduces F19's `sel` numbers;
  - a config-dump diff shows every knob is bit-identical when off.
- **GPU smokes:**
  - a 50-iteration training smoke per new path;
  - an observation dump confirming bug b and the v2 layout;
  - T* neutrality rows bitwise against the saved F19 rows.
- **Gates:** STOP 0, STOP 1 and the gate read are evaluated by the validated read-out against the pre-registered
  `thresholds_site_v1.json`. Results go into LOG, REPORT and CHARTER.

## Risks

- A statically stable hexapod may probe holes blind (gate c guards this; remedies are pre-registered).
- Curriculum stall on pits, the exploration trap (shallow start, fall-aware promotion, stall stop).
- Plant reach limits on drops and rises at 180 kg (FK caps; gate rows run at 0 kg).
- Mirror or permutation bugs from the new scan (involution tests, fable review).
- Hazard ranges are typical construction numbers, not a survey of your sites; a site survey should replace them.

## Left for implementation (deferred audit findings; check each)

1. **Curriculum.** `promotion_mask` needs `failed` / `crossed` inputs; define "crossed" per kind. Blockers demote
   only on a fall or crash, so correct stopping does not net-demote them.
2. **Stage-gate plumbing.**
   - `zero_kg_judge` is parametrised on p2a: re-base `its_past` and the side22 reference on the site stage.
   - The site overlay carries p2a's non-terrain knobs (ACTION_RATE_W −0.05, COLLISION_W −2.0, EDGE_W −0.3,
     DR_PUSH 0.5, PROMOTE 0.7:0.4). Check EDGE_W before adding the 5 cm edge term.
   - Declare the +3000 extension in the spec before lock.
3. **Friction and restitution dose.**
   - The ground's restitution is 0, so a `multiply` restitution combine gives 0: set restitution's combine mode
     separately.
   - A separate μd draw needs a custom event.
   - The smoke reads both coefficients and both combine modes.
4. **STOP 0 attribution.**
   - The completed-episode base rate is undefined where T* completes nothing: fix a fallback before the site rows
     are read.
   - Ledge-up needs a riser-contact or pitch rule.
5. **Gate e producer.** A recorder for chassis force plus kind-raster attribution, excluding fall-time ground
   contact. The blocker row also runs for seed B.
6. **Gate b co-gate.** Specify the margin at STOP 0, with the v1.2 0.70 floor as an anchor; it is undefined if T*
   completes no episode.
7. **Rows and recorders.**
   - Step 6 includes T*-ablated suite and field_light rows (gate c's validity at STOP 0).
   - Name which rows record observation banks (about 2× row cost): the pilot's banks for STOP 1, and the new
     teacher's on its es1–2 primary rows.
8. **`flat` stance reference.** Body height above the nominal ground, not the median of the feet; the latter jumps
   when feet are in a pit.
9. **Unstated defaults.**
   - STOP 1's band between half and full thresholds: set the default before the pilot.
   - Step 9: if a relaunch differs from the original by more than 0.04, which launch counts.
10. **History rule.** It is probably vacuous (no trench row is both ≥ 0.3 m wide and ≤ 0.21 m deep). Build the
    3-frame knob in step 5 anyway, so code_sha does not move after STOP 0.
11. **Observation checks.** The reserved latency channel reports the realised delay. Check the obs dump under the
    stripped eval env.
12. **Geometry overlap.** Chest blockers (0.6–1.2 m) overlap low straddle objects (0.15–0.70 m): separate them
    by height or footprint.
13. **Geometry knob.** `site` hangs on `KRABBY_FLAT_TERRAIN_GEOM`, so stage rows built from the site-stage env still
    run their declared ring / field.
14. **Pilot config.** The pilot uses F19's DR and payload, plus the blocker column and terms.
15. **Payload line.** 135 kg is T*'s budget-bound level; a T*-equivalent fails it about 20 % of the time. The HALT
    text should say so.
16. **Known difference.** v2 routes true velocity into the estimator slot; T*'s scan slice carried the true
    velocity.
17. **Context precision.** The bump figure is a single-cell change at a flat-patch linearisation. 135 kg is T*'s
    max_stable; the robot as built weighs 230 kg.
