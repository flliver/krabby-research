# Construction-site teacher — CHARTER (decision log)

Plan: `PLAN.md` (audited, 3 passes; approved by the user 2026-10-28). Literature review:
`../lit-review-construction-terrain-dr.md` (14 / 14 claims verified). Execution record: `LOG.md`.

Every decision below is recorded before the number it governs is read. Stop points are decide-record-notify; HALTs
wait for the user.

## 2026-10-28 — approved

- Settled 1–10 as in PLAN.md (route: warm-start pilot then from-scratch v2 rebuild; soft ground P2; payload 0–180 kg
  visible; cap 60 GPU-h, one remedy max, cap = stop and ask; history rule at STOP 1; second training seed; blockers
  with "don't crash, stopping acceptable"; crash line ≤ 10 %; field_hard ≥ 0.635 miss → +3000 then HALT).
- Audit: cap reached; user chose "Accept as is". The pass-3 fixes were not re-audited. The 17 deferred items in PLAN
  "Left for implementation" are resolved during implementation and recorded here as they are decided.

## 2026-10-28 — interface design accepted (`DESIGN.md`, revision 1)

Designed (opus xhigh), critiqued (fable high: 6 blocking interface defects, all fixed; 3 critique points rejected
with reasons in DESIGN §11.4), revised. Decisions beyond the PLAN, accepted here before any code runs:
- v2 writes the tile-flag columns 11–12 as the constant pair (1, 0) — the non-deployable "on flat" shortcut is
  removed from the teacher, as the student already does.
- Site foot friction: one draw per env, shared by all six feet (dynamic = static × U(0.7, 1)).
- The existing `KRABBY_EDGE_W` term (drifting lookup, one-pixel risers, level > 3 gate) is not the PLAN's 5 cm term;
  site stages use the new `KRABBY_SITE_EDGE_W` instead.
- Blocked-path slack: on blocked steps every reward term that reads the planar command sees a zeroed command (not
  only the L1 tracking target), so a robot that stops at a blocker is not taxed by the stepping/forward-progress
  terms. This implements settled 8 ("stopping is acceptable"); the swap / keep lists are pinned to F19 p2a/p3a/p3b
  and the applier refuses an unlisted command reader.
- `run_phases.py` EVAL_CARRY gains `KRABBY_OMNI_OBS_LAYOUT` / `KRABBY_OMNI_HIST_FRAMES` (defaults write nothing),
  which moves eval_sha once at the campaign start (milestone boundary, memory hash-pinned-files-editable); scoring
  code is unchanged and the step-6 neutrality row checks T* bitwise.
- Open (decided at the named stop, recorded here when decided): crash force threshold rule (STOP 0); impact
  angular-rate limit (from the offline replay, before the pilot).

## 2026-10-28 — implementation decisions (W1–W5 landed; before any GPU number)

- **Impact termination: DROPPED (not armed in any stage).** The pre-registered offline replay on T*'s rows (W5,
  DESIGN §11.3 item 2) found no angular-rate threshold that separates falls from healthy episodes: at the 1.5 rad/s
  floor 3.4 % of completed field_hard episodes would trigger (limit ≤ 1 %) and 0 % of falls trigger ≥ 0.2 s before
  `crab_failure` (needs ≥ 50 %); T*'s falls are slow tip-overs (median peak ω_xy 0.67 rad/s in the last 0.5 s on
  holes). The existing fall termination stays. Replay output: scratchpad `w5_replay_tstar_z-0.10.json`.
- **Void proxy threshold −0.10 m** (the void ladder's floor) for rows without a layers dump; with −0.05 m the legacy
  field's 5–12 cm pits counted as void and the 3× check failed (0.82×). At −0.10 m: degenerate holes 0.100 per step
  vs healthy field_hard 0.000 (19× against holes' own completed episodes) — PASS. On site rows the raster defines
  void exactly.
- **Scatter-pit coverage at d = 1:** pooled ray coverage 0.82 over 20 tiles, per-tile min 0.76 (target ≥ 0.80):
  accepted (pooled ≥ 0.80 per d; per-tile ≥ 0.70 asserted). Forced crossing rests mainly on the trench rings.
- **Chest count ladder** cannot place every chest under the 2.5 m clearance rule (about 4 fit); skipped objects are
  counted in `SiteLayout.n_placed` / `n_skipped` at generation; the realised per-tile counts are recoverable from
  each row's `layers.npz` (connected components of the blocker / pit kind per tile). Accepted: the blocker gate is
  about not crashing, not object count.
- **Slack envelope:** kept on the FK toe envelope (+0.25 m swing margin: ax 1.43 m, ay 2.24 m), as DESIGN specified;
  it is about 0.4 m more conservative sideways than the measured walking envelope (|y| max 1.56 m), which can only
  make stopping earlier, never a crash. Recorded, not changed.

## 2026-10-28 — code review closed; step-6 design (before any T* site number)

- Independent review (fable keystone check of PLAN steps 2–5 + opus DR / curriculum / rewards / tooling lens, every
  finding adversarially verified): steps 2–5 no blocking or major defect (v1 neutrality, layout v2, mirror
  involutions, golden field fixture regenerated from HEAD sources and bitwise equal, terrain ladders = DESIGN). Three
  tooling defects fixed: probes.py crashed pooling a non-site reference bank (major); readout now refuses paired
  rows with different code_sha / eval_sha and rows whose eval env carries a training-only site key (except `_sitedr`
  report rows); STOP 0 picks one base-rate source per row, not per seed. `attribution.rules_sha256` is now
  `a7a00911…` (recorded at STOP 0). `readout.py --f19` 91 / 91.
- **Step-6 design (frozen now):**
  - Site rows read the upper ladder: `KRABBY_SITE_DIFF 0.6:1.0` on every kind (blockers too), one row per kind.
  - Stage A: T* on every site row at es1 (observation banks) and es2; Stage B: T*-`flat` twins only on rows with T*
    pooled completion ≤ 0.60 (the STOP-0 completion criterion — a row above it cannot qualify), plus the validity
    rows (T* and T*-`flat` on suite@1 and field_light@1) and T*-`flat` field_hard es1–2.
  - Neutrality: interleaved ≥ 2 clean-baseline (HEAD 2bcc01ae checkout) and ≥ 2 new-code launches of T*
    field_hard@1 (Student-Play, `--policy-role teacher`, `p3b.field_hard.env`), class membership against each other
    and the saved F19 row (the s81 step-3a rule); plus the site_rec wrapped-vs-unwrapped pair.
  - Kit smokes before any row: obs_dump v1 / v2, site_dr_smoke, and 50-iteration training smokes of the pilot path
    (v1 + site terrain + site task knobs + F19 DR, warm start from T*) and the chain path (v2 + site + site DR), which
    also give the s/it the re-pricing needs.

## 2026-10-28 — step-6 queue accepted (`scripts/queue_step6.sh`, dry-run validated)

- Smokes use placeholder task-term doses (CRASH_N 50, VOID_W −1.0, BLOCKER_W −0.5, SITE_EDGE_W −0.3) that only
  exercise plumbing; the pilot's real doses are decided before step 7 and recorded here.
- The chain smoke sets `KRABBY_EDGE_W=0` (site stages use `SITE_EDGE_W`); the pilot keeps T*'s −0.3.
- The first new-code neutrality launch (edit1) is T*'s field_hard es1 row of record at the new code.
- Validity rows (T* and T*-flat on suite and field_light) run at es1 AND es2, so STOP 0 reads the gate-c validity
  control over two seeds as the read-out specifies (+≈ 0.7 GPU-h).
- field_light rows go through the site recorder so STOP 0 has crash-force quantiles for the crash threshold rule.

## 2026-10-29 — step-6 smokes and neutrality (decide-record-notify)

- **Smokes PASS.** obs_dump v1 / v2 (stripped + payload) and their compare: bug b confirmed live (the v1 mass
  column reads the clipped 100 for a 158.76 kg body), v2 carries the normalised true mass, every other block matches
  (three check-expectation fixes, ed41d30f / cdde9ecb / d2e809a1; no product change). site_dr_smoke: ground combine
  multiply / max, one foot draw per env, μs 0.25–1.25, μd ratio 0.7–1, restitution 0–0.5, PhysX = event record,
  obs width 1924. Training smokes (50 its, no NaN, every knob consumed): pilot path (v1, site + task terms, F19 DR,
  warm start from T*) **2.189 s/it**, 5.3 GB; chain path (v2 + site + site DR) **2.211 s/it**, 5.4 GB.
- **Neutrality PASS.** Five T* field_hard es1 rows (saved F19 row, 2 clean-2bcc01ae launches, 2 new-code launches)
  are one bitwise class (digest 367b1f4e…); code_sha split as required. No re-anchor: the saved row stands.
- **site_rec pair: first read FAIL, decided PASS under a two-tier rule (recorded as a post-hoc change to a tooling
  smoke, not a gate).** The `--banks` wrapped row equals both unwrapped new-code launches on every rollout array
  (actions, joint pos / vel, torques, body / foot / root pose and velocity, terrain_z, flags) of all 50 episodes,
  every episode record and the aggregate; one element of one diagnostic differed: `leg_contact_force` episode 49,
  step 1720, leg 11, 403.69382 vs 403.6938 (1 float32 ULP). The recorder is read-only (no env write); the value is
  PhysX's reported net contact force, read back and never fed into the sim, so the extra GPU work of the recorder
  shifts a reduction order in the report at ULP level. `rec_pair_cmp.py` now keeps the rollout tier bitwise and lets
  the reported-force norms (`leg_contact_force`, `foot_force_norm`) differ by ≤ 4 ULP, counted: 1 element, 1 ULP.
- **Like-for-like recorder rule (follows from the above).** A ULP shift in a reported force can in principle flip a
  thresholded contact quantity, so every paired comparison runs both teachers with the same launcher and recorder
  arguments at each env seed: site rows es1 `site_row.sh --banks`, es2 `site_row.sh` (crash recorder only); suite
  es1 `--banks`, es2 crash only; field_light es1–2 `site_row.sh`; field_hard `gate_row.sh`. So the new teacher's
  observation banks are recorded at es1 only (PLAN deferred item 7 said es1–2): gate d is a within-network contrast
  and T*'s reference banks are es1.

## 2026-10-29 — STOP 0 (decide-record-notify): frozen `thresholds_site_v1.json`

Frozen 03:07 by `scripts/make_thresholds.py --freeze` (sha256 `98f2ea0a…`) from `results/stop0/stop0_read.json`, a
`readout.py --stop0` read of `results/stop0/thresholds_draft.json` (sha `6342bfac…`); attribution rules `a7a00911`
(unchanged since frozen). No new-teacher number exists. Step 6 cost ≈ 3.4 GPU-h (budget 6–8): stage A 25 T* rows,
stage B 20 rows (14 T*-`flat` site twins + suite / field_light / field_hard flat es1–2), all rc 0.

- **T* on the site rows (pooled es1–2, n 200).** Completion: trench 0.000, ledge_down 0.000, pits 0.005, terraces
  0.36, snags 0.42, rubble 0.46, ledge_up 0.49, blockers 0.775, straddle 0.835, ramps 0.87. On trench / ledge_down T*
  tracks at full speed (0.92–1.08) until it walks off the edge; trench falls are late in the fwd hold on a near-radial
  approach (179 / 200 in fwd), ledge_down falls all in fwd (drop 0.23–0.35 m). On ledge_up, terraces, snags, rubble
  and straddle every T* completion is a STUCK one: completed episodes never get past the first hazard (root r_max
  1.2–2.1 m vs tile crossing radius 3.2–4.1 m), so completed-and-crossed is 0.00 on all seven candidates (ramps, free
  walking: completion 0.85–0.89, crossed 0.75–0.79).
- **Qualification (rules frozen before the rows were read).** Hazard-caused (fall-window rate − base ≥ 0.70, base ≤
  0.10): trench 0.995 / 0.029, ledge_down 1.000 / 0.068 qualify. pits 0.990 / 0.891 (base from its single completed
  episode's 64 windows; the fallback would read 0.196, also failing), ledge_up 1.000 / 0.672, terraces 1.000 / 0.771,
  snags 0.974 / 0.394, rubble 0.870 / 0.534 fail: their event rules fire during routine contact, so step-up and
  clutter kinds cannot qualify under these rules (a structural property, recorded, not changed post hoc; for a later
  campaign MIN_WINDOWS should count episodes, not windows). All rows scan-visible (share 1.0) and within the FK caps
  (fk_reach caps are dicts: `readout.traversable` fixed to read them; it raised before).
- **Primary rows: `site_trench__omni`, `site_ledge_down__omni`** (rule fixed before the twins were read: one row per
  hazard family void / step / clutter, lowest T* completion first; clutter has none). Gates b–d certify void and drop
  crossing only; the verdict text must say so. **Secondary rows** (pits, ledge_up, terraces, snags, rubble):
  REPORT ONLY for the new teacher es1–2 (`readout.secondary_report`, flagged when new < T* − max(0.05, 2 SE) on
  success or completion); their 4.0–4.1 m crossing radii need ≥ 0.86–0.88 tracking, so their success column
  understates every teacher (paired, so comparable).
- **Validity control PASS.** T* vs T*-`flat`: suite own-hold survival 1.000 vs 1.000 (n 2000), field_light 1.000 vs
  1.000 (n 200): gap 0.000 on both (≤ 0.05). The knob acts on site rows (ledge_up +0.06, terraces +0.05, snags −0.05).
- **History rule: vacuous → keep T*'s 10-frame history** (trench depth 0.31–0.45 m, ledge 0.23–0.35 m > 0.21 m).
- **Frozen lines (beyond the PLAN defaults).**
  - gate b `statistic` = completed AND crossed (root reaches the tile's `tile_cross_r`, the curriculum's own rule);
    the PLAN's lines apply to it; plain completion is reported. Co-gate `track_line` = max(0.70, T* median − 0.10)
    → 0.70 on both primaries (T* completes nothing there), read over the SUCCESS episodes, on es1–2 and on the es3–4
    confirmation. "Gain lines pass, co-gate fails" reads *gain present but poorly tracked* (HALT, the user decides),
    never "no gain over T*" (`fail_kind`). Calibration: T* stuck rows read 0.34–0.59 on this statistic, free
    field_hard 0.95 (p10 0.87); trench / ledge_down crossing needs ≈ 0.66–0.69 uniform tracking.
  - gate c `statistic` = the same (the scan-ablation gap on completed-and-crossed); completion gap reported. A rim
    refusal that needs the scan is not perception-dependent crossing. T*'s gap: 0.000 on both primaries. A missing
    validity row → INCOMPLETE; a failed new-teacher suite validity → `ABLATION_INVALID` (its own PLAN row).
  - gate d: hazard state = a moving-command state (|cmd_xy| > 0.05) with a hazard cell within 0.5 m of a foot (trench
    pixels; on ledge_down a cell > 0.05 m below the root's cell, the drop); reference = the teacher's OWN suite es1
    bank's moving states (width checked); within-row far reference (> 1.2 m) and the pre-STOP-0 definition reported.
    T* contrast 0.988 (trench, 1906 hazard states) / 1.012 (ledge_down, 2396) vs 42 000 suite states; line for the new
    teacher = 2 ×. Residual confound, recorded: a site-trained network may carry a general site-vs-flat saliency
    shift (the rows leave no usable within-row far reference: the 2 m-wide robot has the drop within 0.5 m of a foot
    on 96 % of moving pad states); gate d sets only the "terrain-responsive" label, gate c is the decisive test.
  - gate e `crash_n` = 50 N: the registered rule max(50 N, 3 × p99) over non-foot |F_xy| (body × step) on T*
    field_light es1–2 gives the floor (99.78 % zeros, p99 0, p99.9 92 N; nonzero p50 83 / p99 608 N). T*'s blocker
    crash rate is insensitive (0.86 / 0.82 at 50 N, 0.85 / 0.78 at 500 N); gate e reports the new teacher's rate at
    100 / 250 / 500 N too. Reset-frame deaths (n_steps ≤ 1: T* blockers es1 5, es2 9 envs; contact spike in the reset
    state, no blocker within 1.85 m; no other row has any) are left out as the UNION of both arms per seed; INVALID if
    the sets differ by > 2 envs or the union exceeds 15 %. Cause not found; the blocker column may see the same at
    training resets — watched at STOP 1.
  - `stop1.slope_threshold` 5e-4 levels / it; gate a suite trained translate [fwd, side, back, diag] with R / Rg from
    the v1.2 resolution file; gate d `env_seeds` [1].
  - Pairing (INVALID otherwise): paired site rows share terrain (layers kind / level / tile_d / origins) and spawns;
    cross-teacher pairs share launcher and recorder args (gate e, the suite line and STOP 1's blocker read included);
    a teacher vs its own `_flat` twin is exempt (rollout bitwise under the recorder). So every site row and site twin of
    the pilot and the new teacher runs through `site_row.sh` with T*'s per-seed recorder args.
  - T* rows pair only at their step-6 code_sha / eval_sha; if either moves before step 9, the T* rows step 9 needs are
    re-run as `SITE9_tstar` (the one pre-registered edit of the frozen file).
- **Independent review before the freeze** (two rounds, 15 agents; `results/stop0/review{1,2}_findings.md`). Round 1
  (3 lenses + skeptics): the co-gate median let up to half a gain be refusals; gate d compared unlike pools; freeze did
  not enforce the validity control; gate c merged validity into FAIL; reset deaths; one finding refuted (oblique
  trench crossing). Round 2 on the fixes: a `guarded(fn=)` collision that would have crashed STOP 1; gate c still on
  completion; co-gate still pooling refusers; gate d's window class still degenerate; pairing missing from gate e /
  suite / STOP 1; freeze guards bypassable. All fixed in `readout.py` / `probes.py` / `make_thresholds.py` (campaign
  scripts, outside code_sha); `tests/unit/test_site_teacher_tools.py` 50 pass; every read-out mode runs on the frozen
  file (INCOMPLETE without new rows).
- **Pilot task terms (offline replay on T*'s es1 site rows, `results/replay/`).** Void penalty: PASS (fallen
  trench / pits 0.023–0.053 per step, on 91–96 % of falls; completed 0; exactly 0 on all 131 legal-descent episodes) →
  `KRABBY_SITE_VOID_W=-1.0`. 5 cm edge term: FAIL (0.10×: it fires 0.36–0.67 per step on healthy terrace / rubble /
  snag walking) → not armed (`SITE_EDGE_W` unset; T*'s `EDGE_W −0.3` stays in the pilot). Blocker contact: the
  fall-based 3× reading fails (0.70×: T* completes 90 % of its blocker episodes while pushing walls, 0.17 bodies per
  step) — the split is wrong for this term (completion is not "healthy" there); armed because the PLAN (step 7, item
  14) requires the blocker terms in the pilot → `KRABBY_SITE_BLOCKER_W=-0.5`, `KRABBY_SITE_CRASH_N=50` (= the gate).
  Impact termination stays dropped (replay FAIL again). `SITE_SLACK=1`, `SITE_PROMOTE=1`.

## 2026-10-29 — step 7 pilot design and STOP-1 defaults (before any pilot number)

- **Pilot** (`scripts/queue_step7.sh`, dry run clean): `envs/pilot.train.env` = F19 `p3b.distill.env` (T*'s training
  env: F19 DR, payload 0–180 kg, phase 2a preset) + GEOM site with the DEFAULT mix (flat 4, legacy field 4, pits 2,
  one column per other kind: flat 0.2 / field 0.2 / hazards 0.6), site d 0:1 on the curriculum, + the STOP-0 task
  doses; obs v1; no site DR; impact off. Resume T* `model_25992`, 2000 iterations, 256 envs, seed 19 (final
  `model_27991.pt`), audited by `step6_envs.py check` (6 intended keys vs F19's p3b record).
- **STOP-1 rows** (NAME `SITE7_pilot`, T*'s launchers and recorder args per seed, so they pair): trench / ledge_down
  es1 `--banks` + es2, their `_flat` twins es1–2, field_hard es1–2, blockers es1 `--banks`, suite es1 `--banks` (the
  pilot's own gate-d reference); CPU probes on its es1 banks; `readout.py --stop1`.
- **STOP-1 rules** (PLAN step 7, on the frozen statistics: gain and gap on completed AND crossed, pooled es1–2):
  continue if any of gain ≥ 0.10, ablation gap ≥ 0.10, saliency ratio (pilot contrast ÷ T*'s, mean over the two rows)
  ≥ 2; re-plan if all three are below half (0.05, 0.05, 1.0) or field_hard is below T* − 0.10; stop on a stalled
  non-blocker kind (last-100-iteration level < 2.0 and track p50 < 0.4); stop and ask before step 8 if the pilot's
  blocker crash rate (es1, live episodes) is not ≥ 0.10 below T*'s.
- **Default for the band (PLAN deferred item 9), fixed now:** none of the three reaches its line but not all are below
  half → **continue to step 8**, recorded. The pilot is warm-started on v1 (the mis-sliced 0.3 m scan, mass clipped);
  the from-scratch v2 rebuild is the test it cannot run, and step 9's gates decide acceptance.
- History rule: no history-rule row (STOP 0) → 10 frames, whatever the pilot reads.
- Re-price before step 8 from the measured chain s/it (2.211, smoke) and the measured row costs; stop and ask if the
  projection to the end of seed B exceeds the 60 GPU-h cap.

## 2026-10-29 — step-8 chain spec and pre-pin decisions (before any chain number)

- **Spec** `chain/pipeline_site.yaml` (with `chain/threshold_inputs.yaml` and its own lock beside it; the spec dir is
  `chain/`, so the lock pins none of the campaign's `scripts/` and STOP-1 / step-9 script work cannot GUARD-halt the
  queue). F19's chain through `pipeline.py`: s1 6000 → c4 1500 → c5 1500 → c6 2000 → c6x 4000 → **site stage (id
  `p2a`, kept so F19's v1.2 p2a lines and the 0-kg reference key on it) 11000** → p3a 3000 → p3b 3000 → tstar pick;
  v2 on every stage; site terrain / task doses / site DR from the site stage on; `row_strip` = the 15 site keys on
  the site stage, p3a and p3b; seed A = walker seed 19. Drafted, then reviewed independently (fable·high + opus),
  then fixed; `chain/spec_audit.py` checks every stage against F19's spec plus exactly the declared delta;
  `chain/offline_checks.sh` 0 failing. The lock is provisional until the pin.
- **The settled-10 extension is applied unconditionally: the site stage trains 8000 + 3000 = 11000 iterations.**
  (1) `pipeline.py` cannot extend a stage conditionally, and a TP edit or re-lock mid-chain GUARD-halts the queue
  (both reviews). (2) The frozen slope rule would fire on nearly every outcome: on the live pilot the any-of-9-hazard-
  kinds rule fires in 55 of 56 sliding 1000-iteration windows (single kinds swing across 5e-4 within ~200 its; loop-back
  levels oscillate), so the conditional rule is in practice the unconditional one. (3) Settled 10's outcome is kept:
  field_hard < 0.635 on the 11000-iteration head is the site gate's own FAIL HALT. Only "slopes flat AND field_hard met
  at 8000" differs from the PLAN wording; it costs 2.06 GPU-h inside the cap. The trigger rules are read and reported on
  the head (`chain/site_ext_trigger.py`), never acted on; no second extension.
- **Seed B** (walker seed 20; site → p3a → p3b from seed A's c6x head; site stage = A's 11000) runs the PLAN's
  replication rows only (16 rows, 4 with banks), not F19's stage rows. Its executor (a TP first-stage checkpoint resume,
  or a campaign queue) is built after seed A's step-9 read, when it is allowed to launch and no pinned run is live; it
  gets its own spec and lock.
- **Preflight before the pin** (`chain/preflight/pipeline_preflight.yaml`, run PF, ~0.7 GPU-h): 50-iteration s1 v2 on
  Omni-Walk through the driver, the Walk 1b → 1a resume, the Walk → Teacher resume into the site stage under v2 + site
  DR, a p3a payload window, the driver's suite eval on both tasks, side22@1 and field_hard@1 through `gate_row.sh`.
  These three v2 paths have never run. Pass = heads 49/98/147/196, no DRIVER / GUARD / CRASH / INFRA / LIVE / INVALID
  halt, both rows rc 0. A product-code fix it forces moves code_sha before the pin (T*'s rows then re-run as
  `SITE9_tstar`).
- **Step-9 fill and identities** (the frozen file is not edited; the fill is applied to a copy whose only differences
  are the pre-registered null fills): `SITE9_new` = seed A's **p3b** head; `gate_a.payload.stage_read` =
  `chain/A/gates/p3b.json` (its `max_stable`; `stage_reads/p3b.json` has none); p3b's paired 0-kg PASS is a
  precondition — on a FAIL, stop and ask before step 9. `SITE9_newB` = seed B's p3b head.
- **Live collapse line unchanged** (crab_failure > 0.6 over 200 its after +300, or episode length < 0.5 × the c6x tail).
  Reference: crab_failure at +300..500 = 0.323 (F19 c6x → p2a), 0.360 (this pilot, episode length ~1610 vs T*'s ~1790).
  The site stage starts from a ring walker under site DR, which neither covers; a LIVE kill is read against these and
  the resume path is `continue --accept-chance`.
- **The worktree holds the chain heads** (`parkour/logs/rsl_rl` under this worktree); it must not be cleaned up before
  the heads are bundled. Rows go to the absolute `parkour/outputs/site_teacher/chain`.
- **Re-price** (measured 2.211 s/it on the chain path; F19's stage and row walls): seed A 24.8 GPU-h (25.5 if p3b holds
  180 kg), seed B 13.4, step 9 8–10, preflight 0.7, spent ≈ 5.9 → **52.8–55.5 GPU-h; worst case 58.9** (preflight forces a
  code fix and T*'s rows re-run). Under the 60 cap: no stop-and-ask. Re-checked at STOP 1 with the pilot's measured cost.

## 2026-10-29 — STOP 1 read: the blocker stop-and-ask fired

- **Read** (`results/stop1/stop1_read.json`, frozen `thresholds_site_v1.json` sha 98f2ea0a; pilot `SITE7_pilot`
  model_27991 vs T*, paired, all 16 rows OK): primary-row success (completed AND crossed) **0/200 vs 0/200** on trench
  and on ledge_down (gain 0.0; completion also 0 vs 0); flat-scan ablation gap 0.0; scan-saliency contrast 1.03 / 1.00
  vs T*'s 0.99 / 1.01 (ratio 1.01); field_hard **0.935 vs 0.87** (+0.065, SE 0.031); blocker row es1 crash-episode
  rate **0.916 vs 0.905** (reset-frame deaths {13, 22, 27, 28, 78} excluded from both), fall rate 0.147 vs 0.158.
  Curriculum (mean level, last 100 its): pits 0.008, straddle 0.0, trench 0.14, terraces 0.21, ledge_up 0.69, snags
  0.71, rubble 0.82, ledge_down 1.20, ramps 2.31 (blockers walls 1.29, chests 0.91; legacy 5.5–5.9); track p50 0.70–0.84
  on every kind, so no kind is "stalled" by the rule; no slope above 5e-4.
- **Rules:** continue-any: none. All-below-half: no, by 0.012 (saliency ratio 1.012 against the 1.0 half line, which
  is also the no-effect value). field_hard drop: no (it rose). Stall: none. **Blocker: the crash rate is not ≥ 0.10
  below T*'s (it is 0.011 above) → stop and ask before step 8** (pre-registered). The band default (continue) does not
  override it. History: 10 frames (no history-rule row).
- **Meanwhile** (reversible, inside the cap): the step-8 preflight (`chain/preflight`, ~0.7 GPU-h) runs, because any
  rebuild needs the three untested v2 paths checked; and a CPU diagnosis (`results/stop1/diag/`) asks why the blocker
  term, the hazard curriculum and the primary rows show no movement. Nothing of step 8 launches before the user answers.
- Spent so far ≈ 5.2 GPU-h (step 6 3.4, step 7 1.8) + the preflight 0.7.

## 2026-10-29 — preflight try 1: the driver ran a mixed tree (fixed); STOP-1 diagnosis (awaiting the user)

- **Preflight try 1 found a launch bug, not a v2 bug.** `tools/launch_candidates.sh` starts the driver as a systemd
  *service* unit, which starts from the user manager's environment: the caller's PYTHONPATH never reached it. In the
  driver, `train.py` inserts THIS checkout's `parkour_tasks`, but `scripts.*` (runner, PPO, actor) and
  `parkour_isaaclab.*` (env, terrain, actions) resolved through the editable `.pth` to the MAIN checkout (branch
  main, no site-teacher code). The 50-it s1 head was v2-shaped but saved by main's runner without its layout record;
  the driver's suite eval (worktree code) refused it and Kit hung after the exception until the driver's 3600-s
  timeout. The chain would have trained on a mixed tree under this checkout's code_sha. Steps 6–7 are unaffected:
  every row and the pilot ran through `--scope` launchers (`gate_row.sh`, `site_row.sh`, `kit_run.sh`) that inherit
  PYTHONPATH. **Fix:** `launch_candidates.sh` passes `--setenv=PYTHONPATH=<this checkout>/parkour/parkour_tasks:<this
  checkout>/parkour` (outside code_sha / eval_sha; identical to the `.pth` in the main checkout; TP tests 87 pass).
  Both chain locks re-written (only the launcher drifted; code_sha f996a87d / eval_sha 7c561db4 unchanged). Try 1's
  run dir kept as `chain/preflight/PF.try1_mixedtree`; the driver was stopped with no Kit alive (`systemctl --user
  stop`); the preflight re-runs from scratch (try 2), driver PYTHONPATH verified in `/proc`. Cost of try 1 ≈ 1.05 GPU-h
  (mostly the hung eval). `launch_phases.sh` has the same pattern but is not on this path; not changed.
- **STOP-1 diagnosis** (`results/stop1/diag/`: three investigations, each re-derived by an independent fable
  verifier, a synthesis and a fable critic). All three problems are real behaviour, not read-out bugs:
  - *Blockers (crash 0.92 / 0.91):* the eval schedule brings the path within knee reach of a blocker in 91–94 % of
    episodes; both teachers walk and turn into it at command speed (tibia 82–86 % of crash body-steps, 500–600 N,
    threshold-flat). The blocked-path slack probes 1.5–2.8 m out, so it is off at contact (blocked at 6–8 % of crash
    steps), mostly outside the v1 scan, unlatched, and has no yaw twin; stopping before contact costs ~1.3–1.5 per s
    of tracking. Blocker columns stayed at level ~1 (d ≈ 0.11) under the crash-demoting promotion. The CHARTER
    2026-10-28 "slack envelope" reasoning is overturned. Gate e needs ~89 % refusals of the row's approaches.
  - *Curriculum:* the CROSS rule's break-even fall rate (≈ 0.21–0.29, crossing reachable in only ~40–65 % of training
    episodes) equals the recipe's flat-ground fall rate (0.23), so competence alone cannot climb; pits / straddle /
    trench / terraces also genuinely fail their level-0/1 geometry (fail 0.43–0.66 vs flat 0.23), unchanged over the
    pilot. The stall monitor cannot fire (track p50 includes fallen episodes).
  - *Primaries 0/200:* the eval band (d 0.6–1 = levels 5.4–9) is 4–5 levels above anything trained; both teachers
    walk off the rim at full speed. 0/200 and the 0.0 gap are floor effects that hide a real blind gain (ledge_down:
    pilot survives +0.87 s, body off the pad 81 vs 7 of 200).
  - *Prognosis of step 8 as specified:* gate e fails its 0.10 line; gate b reads 0/200; gate c 0 by floor → a
    predictable HALT after ≈ 34–36 GPU-h. p3a / p3b also restart terrain levels at U{0,1,2} (critic).
  - *Recommendation (synthesis + critic):* fix the site task in one code_sha move (slack inside the scan, latched,
    yaw twin, telemetry; blocker promotion off the crash flag; CROSS demotes only on failed ∧ ¬crossed; easy bottom
    rung; level carry-over for p3a / p3b; monitor fixes), CPU replays, a 2000-it v1 pilot-2, T*'s rows re-run, then
    step 8 without the +3000 extension (the cap requires it). Revised steps audited first (settled 4).
- **Awaiting the user** (pre-registered stop-and-ask). Spent ≈ 6.3 GPU-h (step 6 3.4, step 7 1.8, preflight try 1
  ≈ 1.05) + preflight try 2 ≈ 0.7.

## 2026-10-29 — user decision at STOP 1: full re-plan first; preflight PASS

- **User (STOP-1 question):** route = **"Full re-plan first"**: write and audit a revised PLAN covering the
  site-task fixes, then decide again; **no GPU until then**. Report-only easier trench / ledge_down rows (d 0–0.3 and
  0.3–0.6): **yes** (manifest addition, gates unchanged). Gate e (stop in ~89 % of the row's approaches, turn holds
  included): no preference → **gate e stays as frozen**. GPU cap: no preference → **stays 60 GPU-h**.
- **Preflight try 2 PASS** (06:08–06:45, ≈ 0.62 GPU-h; driver PYTHONPATH = this worktree): heads model_49 / 98 / 147
  / 196 (s1 Walk v2 from scratch → c6x Walk resume → site stage Walk→Teacher resume under v2 + site + site DR → p3a
  payload window); Gate 0 empty on every stage; every head carries the v2 layout record (width 1924) at code_sha
  f996a87d; side22@1 and field_hard@1 ran through `gate_row.sh`; FAIL halts only (50-it walkers miss the floors by
  design); queue PARKED. No product-code fix needed for the v2 paths.
- Spent ≈ 6.9 GPU-h (step 6 3.4, step 7 1.8, preflight try 1 ≈ 1.05, try 2 ≈ 0.62).

## 2026-10-29 — re-plan: obstacle-avoidance review (U5), probes G / K / F, PLAN_rev1 audited (3 passes)

- **Literature review** `../lit-review-obstacle-avoidance.md` (user request "run a literature review on obstacle
  avoidance as part of the planning"): 12 / 12 claims held after per-citation verification, 81 references. The
  sub-workflow call failed (scriptPath outside the readable dirs) and was re-run top-level with the script inline.
  One mapping corrected against the code after writing: the site blocker term already counts the tibia
  (`site_rewards.py:18-19`, as a −0.5 indicator above 50 N); only F19's `reward_collision` leaves it out (appendix
  note). E2DRL, SEA-Nav and REASAN spot-checked on arXiv.
- **CPU probes of the review's alternatives** (`results/replan/probe_graded.md`, `probe_stand.md`, `probe_force.md`;
  0 GPU-h, obedient T* / pilot-1 trajectories only):
  - *G (rec 1, 9, 10):* four two-field / debounced variants all fail C3 (crash body-steps 0.82–0.88 vs line 0.95,
    stop − push +0.47 to +0.52 vs +1.0, false-safe 0.02–0.04 → 0.12–0.20); the hold-long latch is only 8–11 % of
    GB's TRUE steps and covers knees still pushing beside the chassis. Swept yaw covers 0.54–0.79 of turn-hold crash
    body-steps (GB 0.95–0.96). T*'s stop from 0.21–0.24 m/s: p90 0.067–0.074 m within 0.48 s.
  - *K (rec 7, 8):* real defect in today's slack view: `effective_command` keeps the raw wz column and
    `heading_target` passes through (`site_rewards.py:264-291`), so on yaw-blocked holds a march beats a quiet stand
    by 0.09–0.12 per s. Fix inside B1: one effective-command tensor read by every twin + facing interception (stand
    wins by +0.17 to +0.30). Predicate → a critic-only obs group (never the 20 reserved actor channels).
  - *F (rec 2, 3):* a force-proportional blocker term equals the indicator where GB acts and is worse on GB-missed
    steps, turn holds and 50–150 N contacts; an ungated tibia term fires on 0.20–0.39 of hazard-row steps. TTC /
    approach terms are redundant with GB.
- **PLAN_rev1.md** (amendment to PLAN.md; 13 steps R0–R11 + R3b; 9,559 words): review integrated (decision per
  recommendation: rec 1, 2, 9 rejected; 4 metrics, 7, 8 defect fix adopted; 3, 10 deferred; 5 → new Q5). Audit
  passes 1–2 (9 + 9 blocking, all fixed) and pass 3 (the cap; opus + fable; 6 blocking, all fixed, not re-audited;
  the six fixes read by the main thread). No frozen gate overruled. Budget 55.3–59.0 GPU-h without the +3000
  extension, 59.2–62.9 with it (Q1).
- **Awaiting the user:** approve / change PLAN_rev1 and answer Q1–Q5 (Q3 informational). No GPU until then.
  Spent ≈ 6.9 GPU-h.

## 2026-10-29 — user decision: PLAN_rev1 approved (R1 closed)

- **User (AskUserQuestion):** approve PLAN_rev1, keep its size; **Q1 (a)** drop the +3000 site extension for seeds A
  and B (settled 10 superseded: a field_hard miss at the 8000-iteration site head is the site gate's FAIL → HALT);
  **Q5 (a)** if pilot-2 does not learn to stop (R2 below half, V ≥ 0.80): stop and ask, no pre-approved remedy;
  **Q2** no promotion vote window; **Q4 (a)** pilot-2 is an exact replica of step 7 plus the three declared keys, no
  site DR. Q3: no frozen gate overruled. Cap stays 60 GPU-h (U4).
- **Recorded before any number (PLAN_rev1 R2):**
  - The CHARTER 2026-10-28 "Slack envelope" decision (FK toe envelope, probes beyond it) is **reversed**: B1 (GB:
    kind-raster corridor from the chassis edge to knee ellipse + 0.16 m + 0.5 m lead, half-width 1.4 m, latched,
    yaw twin within 1.61 m, one effective-command tensor).
  - PLAN step 4's "computed from the height field" now reads "computed from the kind raster".
  - New default-off knobs: `KRABBY_SITE_SLACK_GEOM` (`corridor`), `KRABBY_SITE_SLACK_HALFW` (1.4),
    `KRABBY_SITE_PROMOTE_RULE` (`loc`), `KRABBY_SITE_LADDER` (`b4`), `KRABBY_MAX_INIT_TERRAIN_LEVEL` (9, p3a / p3b
    only), `KRABBY_SITE_CRITIC_OBS` (`1` in every v2 chain stage from s1, blank in pilot-2).
  - `pilot2_lines.json` sha256 is recorded here before pilot-2 trains.
- Next: R2 (the one code_sha move, CPU), R3 (C1–C7 binding), then R3b PF2 on the GPU.

## 2026-10-29 — R2 done; review; four decisions before any pilot-2 number (decide-record-notify)

- **R2** (workflow wf_d24b3d29-8e9, CPU only, uncommitted at this entry): B1 GB corridor + latch + yaw twins + one
  effective-command tensor with `heading_target` interception; the critic group (`KRABBY_SITE_CRITIC_OBS`, EVAL_CARRY
  default `0`, critic width + 4, actor unchanged); B2 / B3loc (`KRABBY_SITE_PROMOTE_RULE=loc`); telemetry (zero-filled
  count tags, metres, T3 bins, blocker step counts); M1 (`KRABBY_MAX_INIT_TERRAIN_LEVEL`); B4
  (`KRABBY_SITE_LADDER=b4`, which swaps the hazard sub-terrain `function` so the dump names the ladder); strip list
  15 → 19. Scripts: `readout.py --stop1b / --lowband / --stall / --check-lines`, product modes of the probes,
  `envs/pilot2.train.env` (pilot + exactly the 3 keys), `queue_r4.sh`, `queue_step7b.sh`, the lowband manifest.
  Through the product code: probes S / G max diff 0.0; C5 2475 / 2475; C4 LOC = B3loc exactly.
- **T1 null replay** (null model pinned first, sha256 `0542ca7e…`): p95 trench 0.1025 m, ledge_down 0.0961 m, so the
  T1 lines stay 0.198 / 0.148 m.
- **Independent review (fable · high):** 6 findings, 4 blocking. F1 (driver whitelist / dump checks for SLACK_GEOM,
  SLACK_HALFW, CRITIC_OBS) fixed by the fixer, who also found that the chain spec's carry prefix `KRABBY_SITE_`
  refuses the new carry key (F5').
- **Decisions:**
  1. **V redefined (F3).** As written (trigger inside v1's rectangle *at the onset* of the TRUE run) V reads
     0.072 / 0.052 on T*'s own blocker rows: at onset the hit cells sit at the corridor's far end (1.36–1.89 m), beyond
     v1's 1.2 / 1.6 m. V < 0.80 would then excuse any below-half R2 and void your Q5 answer. PLAN_rev1 says V on T*
     "would equal C3's v1 share and could never fire": the intent is "the blocker was visible in time". **New V:** share
     of pilot-2's crash episodes (first crash in a GB TRUE run) in which a trigger cell lay inside v1's rectangle at
     some step of that run **at least 0.5 s before the crash** (≥ T*'s p90 stop time 0.48 s, probe K). T* calibration
     (CPU, T* data only): 1.000 / 1.000 on es1 / es2, n 83 / 77, lead p10 1.69 / 1.75 s. Line 0.80 and one-sided use
     unchanged. Rejected: the pooled step share (0.77 / 0.79 on T*, so it would fire on T* itself). Your alternative,
     open until pilot-2 trains: drop V and make R2 binding.
  2. **C4 line (F4).** "F\* ≥ 0.34" reads "F\* ≥ 0.337": the plan defines it as "the lowest B3loc F\*", which probe C
     gives as 0.337 (0.34 was that value rounded). The step-8 early-read fall line stays 0.34 as frozen (0.003 apart,
     below the 0.04 floor).
  3. **Sequencing (F2).** C2's `spec_audit.py` / `offline_checks.sh` parts need the R3b spec edit (19 strip keys, the
     overlays, the carry default) and a re-lock at the new code_sha. They run right after the R3b spec edit and before
     PF2. C1, C2's dump and step-6 parts, and C3–C7 run at R3 before the code commit. All stay binding before any GPU.
  4. **Chain carry prefix (F5').** The spec's `carry_env.forbidden_prefixes` `KRABBY_SITE_` is narrowed in the spec
     (the 19 strip keys plus `KRABBY_SITE_MIX` / `DIFF` / `LADDER` as full keys). No pipeline-tool change (tools_sha
     unchanged). `spec_audit.py` allows `KRABBY_SITE_CRITIC_OBS` in EVAL_ADD and the row envs.
  5. **Critic group on the Student-Play eval path (found on CPU before the commit).** R2 applied the critic record
     to the two RL runners only. Every paired gate row evaluates a teacher on Student-Play (`--policy-role
     teacher`), which builds the runner from the student cfg, so `runner.load` would refuse every critic-armed
     chain checkpoint (`check_checkpoint_critic_obs`) and PF2 would unarm the group. Fixed inside this one code move:
     `CrabHexOmniStudentPPORunnerCfg.__post_init__` calls `_apply_critic_obs` before `_apply_obs_layout`, as the
     layout record already does on that runner. It writes nothing with the knob blank, and the student runner does
     not refuse the knob. The CPU loader `scripts/teacher_load.py` (gate d's saliency) builds the critic at policy
     width + the record's `extra_dim`: T* loads unchanged; a synthetic armed copy loads with an identical actor
     forward. Tests: `test_site_critic_obs` + `test_site_network_v2` 42 passed. PF2's `gate_row.sh` rows still
     confirm it on the GPU.
- **Notes:**
  - B4's grid above the knee is a re-draw, not a replay, of pilot-1's grid: the pits draw count depends on the cover,
    and there is one global RNG stream. Training only; eval rows are unaffected (review F5).
  - C7 runs with `--spec manifests/site_step6.spec.yaml` (review F6).
  - The stall clause uses the exact old-ladder level-2 metres (ledge_up 0.1056 m; the plan's 0.115 is ledge_down's).
  - Stall vote window: 100 its.
  - Null-model rim falls sit at r_haz − 0.2 m (moves p95 by ≤ 0.0015 m).
- `pilot2_lines.json` is re-pinned with the new V block and re-frozen at R3; the sha256 goes in the next entry.

## 2026-10-29 — R3 CPU acceptance: PASS after one test-fix round; lines re-frozen

- **`pilot2_lines.json` re-frozen: sha256 `5762766fc332a28d9c1a6f3ee7c96236c40768ea013726405c858df71fb0cae7`.** This is
  the binding STOP-1b lines file from here on. Old frozen copy `565f146b…` moved to the session scratchpad. Key diff:
  `frozen_at`, `provenance.v`, and the new keys `v.lead_s` 0.5, `v.statistic`, `v.decision`. Nothing else changed:
  v.line 0.80, rect v1, the T1 null model `0542ca7e…` and its p95 (trench 0.102513 / ledge_down 0.096063), and
  early_read.fall_line 0.34. V calibration through `readout.episode_probe` on T* (`results/replan/v_calibration.json`,
  sha256 `3ad62e28…`): 1.000 / 1.000, n 83 / 77, lead p10 1.69 / 1.75 s, equal to the scratch replay.
- **C1 (tests).** The first run FAILED on two test defects, not product code:
  - `test_task4_student.py` expected the student runner's `__post_init__` without decision 5's `_apply_critic_obs`;
  - the new M1 test in `test_site_curriculum.py` called `find_spec("isaaclab")`, which raises once
    `test_crab_hex_omni_rsi.py` has stubbed `isaaclab`.

  Both fixed in tests/ (outside code_sha). Re-run:
  - `test_site_*` 665 passed, 1 skipped; `test_task4_*` 283 passed, 18 skipped;
  - whole `tests/unit`: 6206 passed, 211 skipped, 10 failed, 43 collection errors. The failures are 7 `test_mcu_port`
    (no `serial`) and 3 dose-smoke checkpoints not on disk; the errors are missing `zmq` / `serial` / `aiortc`. All
    are pre-existing and identical on the pre-move export.
  - Main-thread re-run of the touched files with the polluter first: 203 passed.
- **C2 (Kit config dumps, new code vs a `git archive HEAD` export).** 10 pairs: pilot, chain/A s1–p3b, and T*'s
  field_hard es1 Student-Play teacher-role eval cfg.
  - agent.yaml is byte-identical in 10 / 10;
  - env.yaml is identical in 10 / 10 after one normalisation (the checkout-local `usd_path`);
  - absence probes are clean (no critic group, no slack / promote / `_b4` attributes, max_init 2);
  - a positive control with all six new knobs set flips every probe;
  - `step6_envs.py check`: 0 failing.

  `spec_audit` / `offline_checks` are deferred to R3b (decision 3), still binding before PF2.
- **C3–C7 PASS.**
  - C3 values: crash body-steps 0.961 / 0.964 / 0.963; first crash 0.954 / 0.965 / 0.939; v1 0.856–0.869;
    v2 0.991–0.996; FP 0 on 9 rows; stop−push +1.13–1.21 / s; stand−march min +0.172 / s; GB within 0.0.
  - C3's T4 pooled reading is 0.99586 (≥ 0.90), so the T4 line stays 0.80.
  - C4: loc drift ≤ −0.995; blocker drift +0.52 / +0.82; F\* min 0.3370.
  - C5: 2475 / 2475 layers equal and 12 / 12 level-0 rungs equal B4.
  - C6a fire iterations equal probe C's. C6b: 2 passed.
  - C7: both manifests unchanged.
- **Independent audit** (`results/r3/R3_AUDIT.md`): every line PASS after the fix round. Two caveats are recorded,
  neither a defect:
  - C4's F\* min is 0.336959 unrounded (pits / rubble / ramps), which is decision 2's "lowest B3loc F\*" exactly
    (LOC − B3loc = 0); it reads 0.3370 at the script's 4 dp.
  - The pilot has no pits row, so the pilot half of the pits drift line is unread.
- Raw C2 dumps (≈ 2.4 MB of yaml / logs under `results/r3/c2_dumps/{new,premove,control,envs,logs}`) stay untracked;
  `compare.json` and the dump scripts are committed.
- Kit use: 21 config-dump launches (no physics), ≈ 0.1 GPU-h. Campaign total ≈ 7.0 / 60 GPU-h.
- Next: commit the code move (code_sha moves), then R3b.

## 2026-10-29 — Code move committed; R3b chain-spec edit PASS; PF2 next

- **Code move committed locally** as 23e8d9e9: code_sha `794c4816a5191d87…` (was f996a87d), eval_sha
  `4f04a278f439078d…` (was 7c561db4). eval_sha moved only through `experiments/tools/run_phases.py` (EVAL_CARRY carries
  `KRABBY_SITE_CRITIC_OBS`), which is the planned change; R4's bitwise T* field_hard row is its GPU check. code_sha is
  fixed from here to R10 unless PF2 forces a product fix.
- **R3b spec edit** (`chain/pipeline_site.yaml`, `chain/spec_audit.py`, `chain/make_preflight.py`, `chain/offline_checks.sh`;
  record `results/r3b/R3B_SPEC.md`):
  - the p2a overlay adds SLACK_GEOM corridor, PROMOTE_RULE loc and LADDER b4; payload.training adds MAX_INIT '9'
    (p3a / p3b only); every stage s1–p3b trains with CRITIC_OBS '1';
  - row_strip is the 19 eval strip keys; p2a is 8000 its with no `site_extension` (Q1 a);
  - carry_env forbidden prefixes are narrowed per decision 4, to full keys: the 19 strip keys plus MIX / DIFF /
    LADDER, with KRABBY_P2R_ / SH_ / SN_STAND_ unchanged. Matching is `startswith`; the only overlaps (SLACK →
    SLACK_GEOM / HALFW, PROMOTE → PROMOTE_RULE) are all forbidden; nothing prefixes CRITIC_OBS;
  - the LADDER open item needed no deviation: gen composes row envs from the eval env plus overlay keys in EVAL_CARRY
    only, so no row carries LADDER; pipeline.py would refuse a non-strip `row_strip` key anyway;
  - the preflight run name is PF2 (try 2's `chain/preflight/PF` stays as recorded). `offline_checks.sh` drops the two
    `site_ext_trigger` steps (they read the removed block; nothing is pre-registered for them under Q1 a);
  - the spec's budget / seed_b / preflight / pin_blockers prose uses PLAN_rev1's no-extension column.
- **Generated envs** (chain A, 64 files; PF2 byte-identical): the committed A envs gain exactly CRITIC_OBS=1 (64), the
  three keys (p2a / p3a / p3b train + distill) and MAX_INIT=9 (p3a / p3b train + distill); no removals. Every eval and
  row env carries CRITIC_OBS=1, OBS_LAYOUT v2 and HIST_FRAMES 10, and no other site key and no MAX_INIT.
- **C2's spec part (decision 3):** `offline_checks.sh` OFFLINE_CHECKS fail=0, SPEC_AUDIT PASS (279 lines, 0 failing),
  regen byte-identical. Locks re-written at code_sha 794c4816 / eval_sha 4f04a278 / tools_sha 909d400c:
  `pipeline_site.lock.json` sha256 `84463a93…`, `pipeline_preflight.lock.json` `405d3061…`. They are written now
  because PF2's guard needs them; PLAN_rev1's R7 re-lock after the M1 estimate still applies.
- **Acceptance record** `results/stop1b/acceptance.json` (sha256 `5d6c8c78…`): C1–C5, C6a, C6b, C7 all PASS,
  c3_t4_value 0.9958617081156502. `readout.acceptance_read` gives PASS.
- **Independent check** (fable · high, `results/r3b/R3B_CHECK.md`): PASS, no finding. It re-ran offline_checks and
  `pipeline.preflight()` (PF2 and A both clean), tabulated all 96 generated env files (0 violations), and ran 14
  scratch mutations; spec_audit refused every one (e.g. CRITIC dropped from c5, LADDER on a row, the extension
  restored, 11000 its, the old prefix restored, SLACK_HALFW set).
- **What PF2 tests first.** The critic group on the Omni-Walk stages and across the Walk → Teacher resume has not run
  on the GPU. PF2 is that check (per R3b, a load failure unarms the group: a blank knob, no code move).
- Next: commit, then PF2 (`pipeline.py run --spec chain/preflight/pipeline_preflight.yaml --run PF2`, ≈ 0.62 GPU-h).

## 2026-10-29 — PF2 PASS; the Student-Play load check FAILS; decision: product fix before R4 (decide-record-notify)

- **PF2** (`chain/preflight/PF2`, 17:34–18:11, ≈ 0.61 GPU-h) PASS, the same pattern as try 2:
  - heads model_49 / 98 / 147 / 196; the queue PARKED on FAIL halts only (50-it floors);
  - both stage rows (s1 side22@1, p2a field_hard@1) rc 0;
  - all four heads carry `omni_critic_obs` (extra_dim 4), critic input 1928 = 1924 + 4, the critic group in env.yaml
    and `critic_obs` in agent.yaml;
  - p2a / p3a train with corridor / loc / b4 (11 `_b4` fns); max_init_terrain_level is 9 on p3a only.

  The critic group therefore survives the from-scratch start, every RL resume and the Walk → Teacher handover.
- **Correction to decision 5's note.** PF2's stage rows run on Omni-Walk-Play (an RL-type runner), so they never
  exercised the Student-Play teacher-role load. I added one check row: Student-Play `--policy-role teacher`,
  field_hard es1, on PF2's p3a head (`scripts/queue_pf2_splay.sh`).
- **It FAILED:** rc 124, no stamp, ≈ 1.5 GPU-h; log `outputs/site_teacher/preflight/PF2/lr/T4PF2_p3a_splay.field_hard__omni.seed001.log`.
  - Runner construction raised `ValueError: the agent cfg records a critic observation group ('critic', policy + 4)
    but the env has none`. The env did build the 1928-wide critic group.
  - Kit then hung after the exception until the 5400-s row timeout. That hang is the harness's pre-existing
    behaviour; it is why the row cost 1.5 h.
  - **Cause.** Student-Play's runner is built from the student cfg (`DistillationWithExtractor`, training_type
    "distillation"). That branch never takes a `critic` group, so `check_critic_obs_width` sees none. Without the
    check, the ActorCriticRMA critic would be built at the policy width (1924), and the strict load of a 1928-wide
    critic would fail anyway.
  - Decision 5's cfg fix was necessary but not sufficient.
- **Why it matters.** Every step-9 paired gate row evaluates the new teacher this way. A failure there, after ≈ 20
  GPU-h of chain, would force a code_sha move after T*'s rows, breaking the same-code_sha pairing.
- **Decision: product fix now, before R4** (PLAN_rev1 R3b: "a PF2-forced product fix moves code_sha before any row
  is spent (back to R2–R3)").
  - Not R3b's alternative ("a load failure unarms it, blank knob, no code move"). The group itself works (training,
    resumes and RL-runner rows all pass); only the distillation runner's eval-side load is missing.
  - The fix keeps both choices open: with it, arming or unarming the critic group stays a spec-only choice at R7.
    Unarming now without it would make re-arming a code move after R4 / R5's rows.
  - Scope: in the distillation branch only, and only when the cfg carries a critic record and the env has a
    `critic` group, the policy's critic is sized from that group. No record means byte-for-byte the old path, so
    T* / pilot-2 / every existing checkpoint are unchanged; R4's bitwise row checks that on the GPU.
- **Sequence:**
  1. the fix with CPU tests (a critic-armed checkpoint loads strictly through a distillation runner from the student
     cfg) and an independent check;
  2. C1 re-run (C2–C7 do not import the runner, to be verified);
  3. commit (code_sha moves), re-lock both specs, offline_checks;
  4. the Student-Play check row again on the GPU (timeout 1800 s), then R4.
- GPU spent ≈ 7.6 + 1.5 = 9.1 / 60 h.
- **Fix committed** (f38af425).
  - CPU record: `results/r3/R3_fix2_distill_critic.md`, plus an independent fable check `R3_fix2_check.md`, PASS,
    no finding.
  - With no critic record, runner construction is bitwise the pre-fix runner in 6 seeded cases (student v1 / v2 /
    v2 group without record; RL v1 / v2 armed / v2 group without record), RL storage shapes included.
  - PF2's real p3a head loads strictly through a distillation runner built from the student cfg; its actor forward
    equals the RL runner's and teacher_load's bitwise. T* loads as before.
  - The new tests fail on the pre-fix code. Whole tests/unit: only the known pre-existing failures. C2–C7 do not
    build a runner, so they need no re-run.
- **New hashes and locks.** code_sha `525161a72c9b749f603873bd74a978ec240f13b977d3a30c5f5245a5f650b7cf` (fixed from
  here to R10); eval_sha unchanged at `4f04a278…`. Both specs re-locked: `pipeline_site.lock.json` sha256
  `417e16f6…`, `pipeline_preflight.lock.json` `3cab2b93…`. offline_checks fail=0, SPEC_AUDIT 279 / 0 failing, regen
  byte-identical.
- **No PF2 re-run.** The change is gated on `training_type == "distillation"`. Every path PF2 exercised (RL
  construction, resumes, RL-runner rows) is bitwise unchanged per the 6-case test. The Student-Play check row is
  re-run instead (1800-s cap).
- **Student-Play load check, try 2 (code_sha 525161a7): PASS** (20:17–20:18, ≈ 0.02 GPU-h).
  - `scripts/queue_pf2_splay.sh`: gate_row.sh rc 0 with a complete stamp,
    `outputs/site_teacher/preflight/PF2/lr/T4PF2_p3a_splay/field_hard__omni/seed001/2026-10-30_00-17-31`.
  - task Student-Play, policy role teacher, checkpoint PF2 p3a `model_196.pt`; the critic group was built 1928 wide
    and the runner record applied; 100 episodes scored (all fall, as expected after 50 its).
  - So step 9's paired-row path loads a critic-armed v2 teacher. GPU spent ≈ 9.1 / 60 h. Next: R4.

## 2026-10-29 — R4 neutrality 1 FAIL by digest (1 ULP in a reported force); step-6 class rule running

- **R4 run** (`scripts/queue_r4.sh`, 20:18–20:22). T* field_hard es1 (SITE9_tstar) at code_sha 525161a7 has raw
  digest `0c3793b0…` against the saved F19 row's `367b1f4e…`. `v0_classes` puts them in two classes. The queue
  stopped by design: no further R4 row ran.
- **What differs.** 99 / 100 episodes are byte-identical. In episode 49 all 29 arrays (actions, joint pos / vel,
  torques, body / foot / root pose and velocity, terrain_z, flags) are identical except one element: `leg_contact_force`
  at step 1720, leg 11, 403.693787 vs 403.693817, which is 1 float32 ULP.
  - This is the element the `--banks` recorder shifted at step 6 (CHARTER "step-6 smokes and neutrality").
  - It is PhysX's reported net contact force, read back and never fed into the sim. Extra GPU work in the process
    shifts a reduction order in that report.
  - So T*'s motion at the new code is bitwise unchanged; only a reported diagnostic moved by 1 ULP.
- **Rule applied as pre-registered** (PLAN step 6 / PLAN_rev1 R4: apply the step-6 class rule, HALT if no class
  matches). `scripts/queue_r4_classes.sh` runs T* field_hard es1 as base1 (clean checkout 2bcc01ae) → edit2 →
  base2 → edit3, then `v0_classes` over saved + 2 bases + 3 edits.
  - If the same-day bases fall in the new code's class: re-anchor and continue.
  - Otherwise HALT and ask you, with the diagnosis. A read-only CPU investigation of which off-path runtime ops the
    R2 move added is running for that report.
- The two-tier rule (rollout bitwise, reported force ≤ 4 ULP) is NOT applied here on my own. It was recorded at step
  6 as a post-hoc rule for a tooling smoke, not a gate, and R4's line is "bitwise".
- **Class rule: PASS, code cleared** (`scripts/queue_r4_classes.sh`, 20:25–20:40, ≈ 0.25 GPU-h; `outputs/site_teacher/r4/classes.json`).
  - V0REPLAY PASS: class A = {saved, base1, edit2, edit3}, class B = {base2, edit1}, no orphans.
  - The clean 2bcc01ae checkout produced BOTH classes on the same day. Its class-B row (base2) differs from the saved
    row in exactly the same single element (episode 49, step 1720, `leg_contact_force`, 1 ULP).
  - Two of three new-code launches are bitwise identical to the saved row (digest `367b1f4e…`).
  - So the flip is process state (the known eval class sensitivity), not the code move. A read-only CPU
    investigation agrees: no changed code path launches GPU work in this env with the knobs off; every new GPU-capable
    path sits behind site mode, a knob or a record.
  - No re-anchor: the saved row's class contains new-code launches, so the saved row stands.
- **Consequence for rows.** Like step 6's like-for-like rule, paired rows are read at the episode level and never by
  digest. A class flip moves at most a reported force by ULPs, below every read's resolution.
- Next: R4 resumes at the trench neutrality pair (`queue_r4.sh --from R.site_trench.es1`).

## 2026-10-29 — R4 complete; R5 pilot-2 launched

- **R4** (`queue_r4.sh --from R.site_trench.es1`, 20:41–21:13): `QUEUE_R4_DONE fail=0`.
  - Neutrality 2: T* trench es1 `--banks` vs its SITE6_tstar row is rollout BITWISE_EQUAL, episode records equal,
    aggregate equal, reported-force differences 0 (`outputs/site_teacher/r4/rec_pair_trench.json`).
  - Then T* es1 SITE9_tstar rows, all rc 0, with T*'s step-6 launchers and recorder args: blockers `--banks`,
    ledge_down `--banks`, the four U2 rows (trench / ledge_down d 0–0.3 / 0.3–0.6, LADDER b4), straddle, ledge_up.
- R4 GPU ≈ 0.6 h plus the class rule's 0.25. **Campaign total ≈ 10.0 / 60 GPU-h.**
- **R5 pilot-2** (`scripts/queue_step7b.sh`, SITE7b_pilot2) launched as specified:
  - an exact replica of step 7 (T* `model_25992`, seed 19, 2000 its, 256 envs, obs v1, F19 DR, payload 0–180 kg,
    default site mix) plus the three keys corridor / loc / b4;
  - then the same ten rows at es1 and the STOP-1b read (`results/stop1b/stop1b_read.json`) against `pilot2_lines.json`
    (`5762766f…`, with the redefined V of decision 1).

## 2026-10-29 — STOP 1b read: STOP AND ASK (stopping not learned; T1 fails on both primaries)

- **Pilot-2** (SITE7b_pilot2, `model_27991.pt`; 21:14–23:07 with rows, ≈ 1.9 GPU-h).
  - Training ran normally: 2.1 s/it, no NaN; corridor / loc / b4 consumed, no critic knob.
  - All ten es1 rows rc 0. Read `results/stop1b/stop1b_read.json` against `pilot2_lines.json` `5762766f…`.
  - Campaign total ≈ 11.9 / 60 GPU-h. This is ≈ 2 h above PLAN_rev1's 9.6–10.0 projection for this point: the hung
    Student-Play row (1.5), the class rule (0.25), and the config dumps.
- **The read's HALT row does not act.** It literally checks R4's first bitwise record; its own text is "neutrality
  failed: … HALT if the class rule fails". The class rule PASSED (above), so neutrality stands and the next rows by
  precedence act.
- **Acting rows (all stop-and-ask):**

  | Row | Reading |
  |---|---|
  | **R2 below half, V ≥ 0.80 (Q5)** | blocker crash-episode rate pilot-2 0.926 vs T* 0.905 (+0.021; line −0.10, half −0.05); V = 1.00 (86 / 86, lead p10 1.84 s) |
  | **T1 fail, M missed: trench** | last-100 mean trench depth 0.075 m vs line 0.198 m; level 0.87; up / down 20 / 20 |
  | **T1 fail, M met: ledge_down** | 0.063 m vs 0.148 m; level 1.11; up share 0.49 |
  | **below half, unlisted: T2** | no kind escapes its level band |

- **Met:**
  - R1 field_hard 0.92 vs 0.88 (+0.04);
  - R4 over-refusal (straddle −0.014, ledge_up −0.049);
  - T3 not rising (−0.057);
  - T4 0.996 (line 0.80);
  - acceptance PASS.
- **Report rows.**
  - **Low-band completion, pilot-2 vs T*:** trench d 0–0.3 **0.62 vs 0.82 (−0.20, SE 0.042; falls 38 vs 18)**;
    trench d 0.3–0.6 0.01 vs 0.01; ledge_down d 0–0.3 0.93 vs 0.97; ledge_down d 0.3–0.6 0.19 vs 0.27.
    Primaries (d 0.6–1) are 0.00 vs 0.00.
  - **Blocked gait:** six-down share 0.001 vs 0.0016, touchdowns 5.6 vs 5.4 / s. Pilot-2 keeps stepping when blocked,
    like T*.
  - **Training crash-given-blocked:** 0.25 (run) → 0.27 (last 500 its) on chests, 0.31 on walls. No downward trend.
- **Per Q5 (a), this is a stop and ask.** Nothing further runs on the GPU until you answer. A CPU-only diagnosis
  (why stopping is not learned, why the curriculum does not climb, why shallow trenches regressed) runs first, so the
  question carries evidence.

## 2026-10-30 — STOP 1b CPU diagnosis, memo and critique (before the question)

Records: `results/stop1b/diag/` (`blockers2.md`, `curriculum2.md`, `trench_regression.md`, `MEMO.md`, an independent
fable critique `MEMO_CRITIQUE.md`; CPU only, 0 GPU-h).

- **Blockers: the incentive was right and pilot-2 ignored it.**
  - GB is TRUE on 0.952 of crash body-steps, with lead p10 2.9 s. Realised stop − push is +1.18 / s at contact and
    +1.33 / s before it (T* +1.14 / +1.35).
  - No training tag moved. Crash-given-blocked by quarter: chests 0.251 / 0.250 / 0.237 / 0.267; walls 0.335 / 0.347 /
    0.280 / 0.275.
  - The robot kept 0.956 of its commanded speed while latched (T* 0.973, pilot-1 0.957) and never decelerated.
  - The actor changed equally on latched and free states (RMS 0.448 vs 0.445).
  - Ranked cause: the PPO update. Latched samples are 3.5 % of a batch, every minibatch is clipped, and the LR is near
    its floor. The critique adds that F19's own p2a stage learned under the same optimiser numbers, so the
    pilot-specific parts are the 3.5 % share and v1's under-used scan.
  - It also corrects the memo's n: only pilot-2 had the verified incentive (n = 1).
- **T1: a skill ceiling, not the mechanism.**
  - Trench 0.075 m / ledge_down 0.063 m sit inside the no-skill-gain null band (null means 0.083 / 0.076 m).
  - Both teachers fall off a cliff at 0.12–0.17 m. Loc and B4 behave as replayed.
  - The primaries need about 0.25 m of skill shift (extrapolated).
- **Shallow trench: real, 21 : 1 discordant falls (McNemar p 1.1e-5).**
  - Pilot-2 drops a foot as often as T* but falls 3–4× as often per drop on 0.12–0.17 m slots. The gait changed:
    higher cadence, 1.6 cm taller stance.
  - The corridor slack cannot fire on trench tiles. B4 + loc kept the trench column below the lost band.
  - Pilot-1 also shared the posture shift; its low-band rows do not exist, so B4 / loc versus site training in
    general is not separated.
- **Critique, verdict "supports with caveats":**
  - option (d) is a budget choice, not a result;
  - gate e's relative falls line is live: pilot-2 es1 +0.084, which passes only via 2·SE 0.115 and could fail pooled
    over es1–2;
  - run the eval-only discriminators before locking step 8, about 0.15 GPU-h: pilot-1 on the low-band trench /
    ledge_down rows, es2 of the trench pair, es2 of the blocker rows;
  - re-pin any early-read null for the c6x walker;
  - pilot-2 shows a run-wide degradation (crab_failure 0.26 → 0.38 by quarter), which may be one phenomenon rather
    than three.
- **Budget re-price** (PLAN_rev1 R6). 11.9 spent + 45.7–48.9 remaining = 57.6–60.8 projected. The top end crosses
  the 60 cap: a stop and ask naming the trims, asked together with Q5.

## 2026-10-30 — STOP 1b decisions (user, all four recommended options)

1. **Blockers: relative lines only.** Gate e drops its absolute line (crash ≤ 10 % of blocker-row episodes;
   **reopens settled 9**) and keeps its relative lines: crash ≤ T* + max(0.04, 2·SE) and falls ≤ T* + max(0.05, 2·SE).
   The blocker terms (corridor slack, latch, yaw twin, BLOCKER_W, B2) stay in the v2 chain as a free second test of
   stopping. Refusal moves to the command / safety layer you plan. The step-9 decision row "e fails" now reads the
   relative lines only.
2. **Eval-only pre-checks before step 8** (`scripts/queue_r6_checks.sh`, six rows, no training; my estimate of
   ≈ 0.15 GPU-h was low, about 0.4 at measured row times):
   - pilot-1 on trench / ledge_down d 0–0.3 es1;
   - es2 of the pilot-2 / T* trench d 0–0.3 pair;
   - es2 of the pilot-2 / T* blocker rows.

   If pilot-1 shows no shallow-trench regression, B4 / loc are implicated, and I come back with a trench-rung spec
   change before the R7 re-lock.
3. **Cap stays 60 GPU-h**, no trims. Reaching 60 means stop, record, ask (settled 5).
4. **New pre-registered stop-and-ask at site-stage iteration 3000:** trench and ledge_down metres at or below a
   no-skill-gain null, re-pinned on CPU for the v2 c6x walker. It is frozen before step 8 launches; the stage keeps
   running while you decide (PLAN_rev1 A2-2).

## 2026-10-30 — Pre-check rows: pilot-1 does not regress; pilot-2's shallow-trench loss replicates; gate e relative lines pass pooled

`scripts/queue_r6_checks.sh` (01:58–02:24, ≈ 0.44 GPU-h, all rc 0). Read with `results/stop1b/r6_precheck_read.py`
(readout's `eps` / `falls_of` / `paired` / `gate_e`), output `results/stop1b/r6_precheck_read.json`.

| Shallow-row pair (d 0–0.3) | completion | falls | discordant falls (exact p) |
|---|---|---|---|
| pilot-1 vs T*, trench es1 | 0.81 vs 0.82 (−0.01, SE 0.046) | 19 vs 18 | 11 : 10 (1.0) |
| pilot-1 vs T*, ledge_down es1 | 1.00 vs 0.97 | 0 vs 3 | 0 : 3 (0.25) |
| pilot-2 vs pilot-1, trench es1 | 0.62 vs 0.81 (−0.19, SE 0.049) | 38 vs 19 | 23 : 4 (3.1e-4) |
| pilot-2 vs pilot-1, ledge_down es1 | 0.93 vs 1.00 (−0.07, SE 0.026) | 7 vs 0 | 7 : 0 (0.016) |
| pilot-2 vs T*, trench es2 | 0.66 vs 0.78 (−0.12, SE 0.045) | 34 vs 22 | 17 : 5 (0.017) |
| pilot-2 vs T*, trench es1–2 | 0.64 vs 0.80 (−0.16, SE 0.031) | 72 vs 40 | 38 : 6 (9.4e-7) |

- **The shallow-trench loss is caused by pilot-2's three keys, not by site training in general.** Pilot-1 (same
  warm start and mix, without corridor / loc / b4) keeps T*'s shallow skill. The most plausible mechanism is
  training depth:
  - B4 + loc held pilot-2's trench column at depth ≤ 0.10 m (B4 levels ≤ 1.3);
  - pilot-1's old ladder held it at 0.146 → 0.105 m, inside T*'s 0.12–0.17 m cliff band, so it kept the skill.

  The corridor's indirect effect is not excluded: the three keys are not separable without another pilot.
- **Gate e.** Pilot-2's es1 falls rise (+0.084) does not replicate: es2 −0.033. Pooled es1–2: crash +0.022
  (SE 0.017), falls +0.027 (SE 0.038). Both relative lines pass; the absolute line (dropped by decision 1) fails.
- Per decision 2, I come back with a trench-rung spec change before the R7 re-lock (the question follows).
  `KRABBY_SITE_LADDER` is global (blank = old ladder, or `b4`), so any per-kind rung is a code move.
- GPU ≈ 12.3 / 60 h.

## 2026-10-30 — Trench-rung decision; CPU deliverables done (gate e v1.1, early line frozen, R7 M1)

**User decisions (both recommended):**
- **Keep B4 + loc** in the site stage: no spec or code change for the trench rung.
- **Gate the shallow rows at step 9.** trench and ledge_down d 0–0.3, es1–2: new ≥ T* − max(0.05, 2·SE) per row, as
  a gate-a line, ≈ 0.3 GPU-h of rows.

**Deliverables** (records `results/stop1b/r6/`; fable check `CHECK.md` PASS, no finding; code_sha / eval_sha unchanged):
- **Gate e v1.1.** `thresholds_site_v1_1.json` sha256 `dcb068d558f5f4f2…`.
  - It is built from v1 (`98f2ea0a…`, untouched) by `scripts/make_thresholds_v1_1.py`. The only value change in 411
    leaves is `gate_e.abs_line` 0.1 → null.
  - `readout.py` now defaults to v1.1; `--thresholds thresholds_site_v1.json` still reads v1.
  - Pilot-2 vs T* pooled es1–2: crash +0.0215 (SE 0.017), falls +0.027 (SE 0.038). v1 FAIL on the absolute line
    only; v1.1 PASS.
- **Site-it-3000 stop-and-ask, frozen.** `step8_early_lines.json` sha256 `3eef9e309aaad2d5…`; tool
  `scripts/early_read.py` `0df740ce…`.
  - Calibration: a no-skill-gain null fitted from the site stage's own window, relative its [1000, 2000) (window mean
    metres and flat fail share), on t1_null_replay's chain (B4, loc, start U{0,1,2}, 4000 replicas, 12 / 13 envs).
  - Line: window mean + p95 of (T − W). FIRE (stop and ask; the stage keeps running) iff trench AND ledge_down are at
    or below their lines; UNREADABLE is reported by name.
  - Operating characteristics: a no-gain run fires 0.88–0.90; an on-track walker (+0.25 m by 8000) is asked
    0.04–0.26. It fires on pilot-2, as wanted. The 6000 read is report-only.
  - It also carries B5 (crab_failure_flat over the last 300 its ≥ 0.34: stop and ask), the stall monitor, T3, T4,
    blocker telemetry and the hold shares.
- **R7 M1 estimate** (`r7_m1.md`): the pre-registered margin rule FIRES on p3b. With starting levels drawn
  U{0..9}, the rolling-200 crab_failure p95 is 0.436 over its 300–500, 0.164 from the LIVE 0.6 line (rule: within
  0.2). The ratio line is never close (p05 ≥ 0.87).
  - **Decision (R7's own rule): lower M1's cap to 3** (payload.training `KRABBY_MAX_INIT_TERRAIN_LEVEL` '9' → '3';
    p3b p95 0.368; worst case 0.387 over four fall tables and the payload-start variant).
  - Rejected: `after` 600, a global value that delays every stage's kill.
  - Residual risk: a site head with a flat fall rate ≈ 0.23 leaves p3b's baseline about 0.11 from the line even at
    M1 = 2. B5 catches only the 0.34 case.
- **Next:** the R7 spec delta (M1 '3') with spec_audit and re-lock, then the step-9 shallow-gate plumbing, then a
  step-8 launch dry check.

## 2026-10-30 — R7 spec delta locked, shallow gate built (thresholds v1.2), early-read watcher; step 8 seed A launches

Pre-launch CPU round (workflow wf_c9fa27c4-61b: three builders, an independent fable check, one fix round; 0 GPU-h).
Records `results/r7/` (`R7_SPEC.md`, `shallow_gate.md`, `early_watch.md`, `CHECK.md`). code_sha `525161a7…` and
eval_sha `4f04a278…` unchanged (dirty []).

- **R7 spec delta.** `chain/pipeline_site.yaml` payload.training `KRABBY_MAX_INIT_TERRAIN_LEVEL` '9' → '3' (the R7
  rule in the entry above). Generated chain/A differs from 557efc92 by 9 lines only: the p3a / p3b M1 value in
  candidates.yaml and the four p3a / p3b train / distill envs, plus plan.json's spec and two overlay shas. No eval,
  row or levels env moved.
  - Chain lock re-written: `chain/pipeline_site.lock.json` sha256 `2bf81c47…` (157 files; spec `857bd33c…`).
  - **PF2 stays the record.** The preflight spec keeps M1 at the 9 PF2 actually ran (`make_preflight.PF2_RAN`), so
    the preflight spec (`cceac95b…`), PF2's files and the preflight lock (`3cab2b93…`) are byte-identical. spec_audit
    declares that M1 line as the only chain-vs-preflight difference (mutation-tested). M1 = 3 is not GPU-smoked; it
    uses the same parse and draw path PF2 ran at 9 (PLAN_rev1 R7: "a spec value, PF2 is not re-run"). Reading of
    the pin_blockers line "re-lock both specs after a spec edit": only the edited spec is re-locked.
  - spec_audit PASS (281 lines, 0 failing); `offline_checks` fail=0; `pipeline.py check --run A` clean;
    `pipeline.preflight(A)` == [] (also re-run by me after the fix round).
- **Shallow-row gate (decision "Gate them").** `thresholds_site_v1_2.json` sha256 `5ff06a2a…`, built from v1.1 by
  `scripts/make_thresholds_v1_2.py`. The only change from v1.1 (411 leaves) is the added `gate_a.shallow_rows` block:
  site_trench_d00_03 and site_ledge_down_d00_03, es1–2 pooled, completion, new ≥ T* − max(0.05, 2·SE), es1
  `site_row.sh --banks` / es2 plain from `manifests/scenarios_site_lowband.yaml`, seed A only (replication false:
  PLAN's replication names a's field_hard / suite lines only).
  - **The gate code lives in `scripts/readout_v1_2.py`, not `readout.py`.** The check found the builder's first
    version had edited `readout.py`, a file `step8_early_lines.json` pins, so the frozen site-it-3000 read would have
    returned INCOMPLETE and the watcher refused to start (blocking finding B1). Fix: `readout.py` restored to its
    frozen bytes `d9d1ee7e…`; the shallow lines and step-9 decision inputs moved to the new module, which loads
    readout unchanged. **Step 9 runs `readout_v1_2.py --gates es12|es34 / --replication`** (it refuses a thresholds
    file without the shallow block). `readout.py` must not change until the 6000 read is done.
  - Check on real rows: pilot-2 vs SITE9_tstar trench 0.64 vs 0.80 (−0.160, SE 0.031) FAIL, as the pre-check.
  - Step-9 rows this adds: the new teacher's four (trench / ledge_down × es1–2) and T*'s ledge_down d 0–0.3 es2;
    the step-9 fill applies the pre-registered `TSTAR_RERUN` switch (names.tstar → SITE9_tstar).
- **Early-read watcher** `scripts/early_watch.py` (`fdf1389d…`). It follows `chain/A/pipeline_queue.log` for the p2a
  LIVE run dir, polls tfevents every 60 s, re-checks the frozen file at start and at read time, runs
  `early_read.py` as frozen at site its 3000 and 6000, and prints one `EARLY_READ it=N verdict=…` line. It never
  calls pipeline.py, signals a process or uses pgrep. 21 unit tests; dry run on pilot-2 reproduces the frozen
  validation read exactly (`parity=PASS frozen=OK`).
  - **Decided: the 6000 mapping.** At 6000 an NS-only fire is written REPORT (the frozen `read_its` says 6000 is
    report-only) and B5 keeps STOP_AND_ASK (PLAN_rev1 Step 8 names 3000 and 6000 for B5).
- Tests: `test_site_teacher_tools.py` + `test_site_teacher_early_watch.py` + `test_site_critic_obs.py`, 156 passed.
- **Launch.** Step 8 seed A (`pipeline.py run --spec chain/pipeline_site.yaml --run A`, ≈ 23 GPU-h) with a
  sentinel watcher and the two early-read watchers. At the 3000 read: STOP_AND_ASK on a fire or B5, the stage keeps
  running. GPU ≈ 12.3 / 60 h before launch.

## 2026-10-30 23:35 — step 8 seed A, site-stage early read at it 3000

- **Flat stages s1 → c6x all PASS** (F19 v1.2 gates, `chain/A/gates/`). c6x head `model_14995.pt`; field_light
  0.87 pooled vs F19 0.965 carried as a watch into the site stage.
- **Early read at site it 3000: RECORD_NOTIFY** (`results/step8/early_3000.json`, frozen lines and tool verified at
  start and at read). Binding NS line NOT_FIRED (trench 0.105 m above its 0.078 m null; ledge_down 0.049 m at or
  below its 0.057 m null; a fire needs both). B5 0.189 < 0.34. The stall monitor fires on trench and ledge_down,
  so the PLAN_rev1 step-8 event row applies: record, notify, the stage continues, the user may kill (the site
  stage is lost, ≈ 1.8 GPU-h at this point). Not a stop-and-ask; no action taken.
- **Reading.** The primaries are near the bottom of their ladders after 3000 its (trench level 1.45, ledge_down
  0.76; pits, straddle and terraces lower still), while field, flat and blocker columns sit at levels 4–6.
  Blocker learning reads positive (T3 crash share falling, T4 0.998). A low primary level at the site head is a
  gate-b risk (step 9), not a gate failure here; the 6000 read (report-only for NS) and the field_hard ≥ 0.635
  site gate at 8000 come next.

## 2026-10-31 01:32 — step 8 seed A, site-stage early read at it 6000 (report)

- **RECORD_NOTIFY again** (`results/step8/early_6000.json`). NS NOT_FIRED, now with both primaries above their
  no-skill nulls (trench 0.110 m, ledge_down 0.062 m); B5 0.170. The stall monitor still fires on trench and
  ledge_down, so the same step-8 event row applies (record, notify, continue). The user did not answer the 3000
  keep / kill question; the default (continue) stands, and with 2000 its left a kill would now lose ≈ 3.7 GPU-h.
- **Reading.** Between 3000 and 6000 the primaries rose slowly (ledge_down level 0.76 → 1.08, trench 1.45 → 1.54)
  while the field kinds climbed to 5.6–6.0, ramps to 3.9. Pits (0.49) and straddle (0.58) stay at the bottom.
  Blocker crash learning flattened (T3 in band; walls crash given blocked 0.27). Gate b (step 9) remains the risk;
  the site gate at 8000 reads field_hard ≥ 0.635 only.

## 2026-10-31 05:12 — step 8 seed A, site-stage gate PASS; p3a launched

- **Site gate PASS** (`chain/A/gates/p2a.json`): field_hard 0.725 pooled es1–4 ≥ 0.635 (F19 p2a 0.772), every
  floor met, no watch flags. Q1 a (no extension) is moot. Head `model_22994.pt`.
- **Watches.** field_light (c6x) cleared at 0.98 / 0.98. New: side ratio 1.14 (F19 p2a 1.06), the largest
  |ratio − 1| in the suite, carried to p3a / p3b as a step-9 gate-a track_err risk against T*.
- **Next.** p3a 3000 its (decisive move_turn stable90 ≥ 0.885 at 90 kg; the 0-kg judge against this head), then
  p3b 3000. Projection: step 8 ends ≈ 11:30 at ≈ 34 GPU-h; step 9 (8–10) and seed B (15–17) fit the 60 h cap with
  little margin, so the cap check is re-read after step 9.

## 2026-10-31 09:05 — step 8 seed A, p3a HALT (FAIL): stable_at_90 and the paired 0-kg check

- **The HALT** (`chain/A/halts/p3a.1.json`, chain PARKED, options accept-chance / amend / abort). p3a head
  `model_25993.pt`. Diagnosis workflow `wf_87be7398-943` (opus re-derivation, independent fable re-derivation,
  training telemetry, options read, opus·xhigh synthesis; result `results/step8/p3a_halt_diagnosis.json`). Both
  re-derivations reproduce the gate to every digit.
- **stable_at_90 = 45 (line 90).** Per-level reads (recomputed from the stamps; the gate files keep only the curve):

  | move_turn survival (es1 / es2, n 200 each) | 0 kg | 45 kg | 90 kg | 135 kg |
  |---|---|---|---|---|
  | site A p3a | 1.00 / 1.00 | 0.965 / 0.975 | 0.885 / **0.825** | not read |
  | — right hand (move_turn_r) | 1.00 / 1.00 | 0.93 / 0.95 | 0.79 / 0.69 | |
  | — left hand (move_turn_l) | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.96 | |
  | F19 p3a | 1.00 / 1.00 | 1.00 / 1.00 | 0.98 / 0.975 | 0.835 / 0.805 |
  | R18 p3a | 1.00 / 1.00 | 0.99 / 1.00 | 0.98 / 0.985 | 0.89 / 0.89 |

  Every other 90-kg line passes with room (translate and turn survival 1.000, turn facing_closed 0.95, h_meas 1.105,
  roll / pitch ≤ 0.08, field_light 0.95). es1 sits exactly on 0.885 (177 / 200). Pooled 0.855 (95 % CI 0.82–0.89);
  P(≤ 165 / 200 | true 0.885) = 0.008. All misses are falls; right vs left hand Fisher p 1.5e-11, dose-response
  with load. **Reading: real, not chance; no precedent** (F19 and R18 both read 0.98 at 90 kg).
- **zero_kg_paired use 1.80.** move_turn ratio p2a → p3a 0.787 → 0.715 (es1, 3·SE binds, use 1.80) and
  0.791 → 0.732 (es2, scaled drift binds, use 1.59); the R18 (1.66) / F19 (2.71) continuation-drift class, not an
  overshoot artefact (under v1.2 translates are judged on track_err). Unjudged: move_turn facing_closed
  0.73 → 0.59 and yaw_progress 0.094 → 0.076 also fell (R18's rose). Everything else held or improved
  (field_hard 0.74 → 0.895, survival 1.0, side22 FAST/FAST; side |r − 1| improved, back / diag overshoot grew within
  margin, uses 0.60–0.77).
- **Telemetry.** No payload- or category-conditional tag; aggregates plateau after +750 (track_ratio_move
  −0.011 / 1k over the last 1500). M1 transient over by +750 (levels ≈ 3.0–3.3); LIVE never near (rolling max 0.43 vs
  0.6). The R7 cap is not implicated; site terrain + site DR (absent in F19's p3a) remain an untested confound.
- **What comes next is the user's.** No document pre-registers a stable_at_90 FAIL. F19's PLAN makes a HALT a
  prompt (accept with disclosure, amend, abort); `--retry` would re-gate the same stamps to the same FAIL. Downstream
  from p3b: the p3b 0-kg PASS is a step-9 precondition (needs move_turn ratio ≥ 0.719 / 0.717; p3a reads
  0.715 / 0.732), and gate a's payload line (max_stable ≥ 135 at p3b) is judged on the same move_turn line. F19's
  p3b lifted its curve one level (135 kg 0.82 → 0.99); one level here would clear 90 and leave 135 near or below
  the line (≈ 1 in 3 by an n = 1 analogy). Budget 31.5 / 60; p3b ≈ 4; step 9 + seed B 23–27 → cap at risk.

## 2026-10-31 — user decision on the seed A p3a HALT: accept and disclose (not chance); run p3b

- **Decision 1 (user): accept, disclose, run p3b** from `model_25993.pt`. Mechanism: `pipeline.py continue --run A
  --accept-chance p3a` (the CLI's only accept path; its auto-text says "as chance", which this entry overrides).
- **Disclosure (for the REPORT).** p3a (model_25993) failed two decisive lines, both reflecting one real move_turn
  regression. (1) stable_at_90: max_stable 45. At 90 kg every line passes except move_turn survival es2 0.825
  (165 / 200) vs 0.885; es1 0.885 (177 / 200), exactly on the line; pooled 0.855 (95 % CI 0.82–0.89);
  P(≤ 165 / 200 | true 0.885) ≈ 0.008, not sampling noise. The loss is the right-hand move_turn hold (0.79 / 0.69 at
  90 kg, 0.93 / 0.95 at 45 kg; left 0.98 / 0.96), all falls; translate and turn survival 1.000 at 90 kg. No
  precedent: F19 and R18 both read 0.98 at 90 kg. (2) zero_kg_paired use 1.80: move_turn ratio 0.787 → 0.715 (es1)
  and 0.791 → 0.732 (es2), the R18 (1.66) / F19 (2.71) continuation-drift class; move_turn facing_closed also fell
  0.73 → 0.59 (unjudged). Every other 0-kg statistic held or improved (field_hard 0.74 → 0.895, survival 1.0,
  side22 FAST/FAST). Accepted so that p3b, the pre-registered step-9 teacher, can run from this head. p3a stays
  tstar-eligible at max_stable 45. No threshold, spec or line changes.
- **Binding reads unchanged:** p3b's paired 0-kg PASS before step 9 (stop and ask on FAIL); gate a payload
  max_stable ≥ 135 at p3b (at real risk; a T\*-equivalent fails it about 20 % of the time, PLAN deferred 15).
- **Decision 2 (user, pre-registered before p3b's result): if p3b passes its 0-kg check but reads max_stable
  < 135, step 9 still runs** for gates b / c / d / e and the rest of gate a. The payload miss is disclosed as a
  gate-a failure; by PLAN's decision rules seed A then cannot be accepted as the head and seed B does not launch
  until the user decides.

## 2026-10-31 14:32 — step 8 seed A, p3b CEILING (max_stable 135); paired 0-kg FAIL fires the step-9 precondition

- **The read** (`chain/A/gates/p3b.json`, v1.2; a ceiling stage never HALTs). max_stable **135** (0 / 45 / 90 / 135
  stable; 180 fails only field_light 0.655 vs 0.85), so gate a's payload line is met. Paired 0-kg check **FAIL**,
  use 2.08: `track_err back` worse by 0.118 / 0.128 vs R 0.0617 (≈ 20 SE; R binds). Pipeline END; its tstar pick is
  p3a (max_stable 45; auto-text "accepted as chance", overridden by the 303f64de entry: not chance) with p3b
  excluded. That pick is reported only; per the step-9 fill it is not the step-9 teacher.
- **Diagnosis** `wf_47169094-fd0` (opus re-derivation, independent fable re-derivation, telemetry, options,
  opus·xhigh synthesis; `results/step8/p3b_zero_kg_diagnosis.json`). Both re-derivations reproduce the gate to
  float precision.
  - **Pure speed overshoot, not a capability loss.** Back hold (cmd 0.22 m/s): 1.130 / 1.132 × command
    (≈ 0.249 m/s, the training back semi-axis 0.25); all 100 episodes per seed > 1.0, 86–90 % > 1.10; survival 1.0.
    fwd flipped 0.97 → 1.06 (passes vs p2a, use 0.71 / 0.57). Side |r − 1| improved 0.141 → 0.040 (the side WATCH
    is the known one-sided artefact).
  - **Load-independent.** Back 1.130 / 1.141 / 1.142 / 1.141 / 1.127 at 0 / 45 / 90 / 135 / 180 kg (T* 0.993 →
    1.037, rising with load). It drifted up through both payload stages (p2a 1.01 → p3a 1.05 → p3b 1.13).
    **Unprecedented**: the earlier maximum back |r − 1| at any stage of F19, R18 or site A was 0.061.
  - **Mechanism (supported, not proven).** The reward pays for overshoot (progress term w 0.6, clamp 1.05 m/s,
    one-sided: net overshoot cost 1.4 vs undershoot 2.6 per m/s), and promotion's track_ratio is uncapped at 1.
    Training logs no per-category tracking tag. F19 ran the same weights and ended at 0.99, so the reward permits
    the drift rather than forcing it.
  - **Everything else held or improved.** field_hard 0.74 → 0.87, field_turn 0.97 → 0.995, side22 FAST/FAST,
    p3a's right-hand move_turn loss gone (move_turn_r survival ≥ 0.97 up to 135 kg). The move_turn ratio drop
    0.787 → 0.728 passes only because the scaled-drift margin doubled (its_past 5998). Unexplained:
    `penalty_foot_idle_when_forward` −0.96 (p3a −0.16, F19 −0.09): a foot airborne > 1.8 s under a move command,
    category unknown. LIVE never near (rolling max 0.485 vs 0.6).
- **Step-9 projection (gate a against T*, es1).** p3b: suite back track_err +0.123 vs 0.0617 (use 1.9–2.0) is a
  FAIL whatever SITE9_tstar reads. fwd +0.054 vs 0.0508 (use 1.01–1.06) is marginal. side / diag / field rows /
  side22 / payload pass. p3a as a swap: side use 2.75 and payload 45 both FAIL. By PLAN's decision rules **seed A
  cannot be accepted as the head and seed B cannot launch**, whatever b / c / d / e read. Gate b is itself expected
  near its floor: primaries trained to levels ≈ 1.1–1.5 against an eval band of 5.4–9, and STOP 1 read 0/200 vs 0/200.
- **Budget.** ≈ 36.1 / 60 GPU-h (step 8 seed A 23.75: s1–c6x 7.6, p2a 7.6, p3a 3.9, p3b 4.6). Full step 9
  +11.4–13.9 (≈ 47.5–50.0); report-only b/c/d/e read +2.5–4; remedy + step 9 + seed B 61.5–66.8 (over the cap).
- **What comes next is the user's** (the precondition: stop and ask). Options: (1) override the precondition and
  run step 9 as pre-registered on p3b `model_28992` (the converse of decision 2, with the same consequence); (5) a
  report-only partial read; (4) stop at step 8 and close; (3) a remedy fine-tune (not pre-registered, over the cap).
  Recommendation (1), plus one rule fixed before any step-9 number: es3–4 run only if b and c both pass at es1–2.

## 2026-10-31 — user decision on the p3b 0-kg FAIL: override the precondition, run step 9 on p3b

- **Decision 3 (user): override the CHARTER step-9 precondition and run step 9 as pre-registered** with
  `SITE9_new` = seed A p3b `model_28992.pt` (26bef775…). No threshold, spec, line or identity change.
  Recorded before any step-9 number exists.
- **Rule fixed now, before any step-9 number:** the es3–4 confirmation rows run only if gates b and c both pass
  at es1–2. field_hard es1–4 still runs, since it is gate a's own field line. With gate a projected to fail,
  es3–4 cannot change any decision row.
- **Disclosure (for the REPORT).**
  - p3b (model_28992) failed its paired 0-kg check (zero_kg_paired use 2.08). `track_err back` worsened by
    0.118 (es1) and 0.128 (es2) against a margin of 0.0617; R binds, about 20 SE.
  - **Back.** The back hold (cmd 0.22 m/s) runs at 1.130 / 1.132 × command, about 0.249 m/s, which is the
    training back semi-axis of 0.25. The site p2a ran 1.012 / 1.004 and T\* 0.993 / 0.988. All 100 episodes per
    seed are above 1.0, and survival is 1.0.
  - **fwd** also overshoots: 1.064 / 1.062 against p2a's 0.973. It passes against p2a (use 0.71 / 0.57).
  - The overshoot does not depend on load (back 1.127–1.145 from 0 to 180 kg). It has no precedent for back in
    F19, R18 or site A; the earlier maximum |r − 1| was 0.061.
  - **Other 0-kg reads held or improved:**
    - survival 1.0;
    - field_hard 0.74 → 0.87; field_turn 0.97 → 0.995;
    - side22 FAST/FAST;
    - side |r − 1| 0.141 → 0.040 (the side WATCH is the known one-sided artefact).
  - The move_turn ratio fell 0.787 → 0.728, as large a drop as p3a's FAIL. It passes only because the
    scaled-drift margin doubled (its_past 5998).
  - **Payload** is a CEILING at 135 kg: 180 kg fails field_light at 0.655.
  - **Projected step-9 outcome.** The user overrode the step-9 precondition, and step 9 ran on this head with no
    spec change.
    - Gate a's suite back line is projected to FAIL against T\* (use about 1.9–2.0), and fwd to be marginal
      (use 1.01–1.06).
    - By PLAN's decision rules, seed A therefore cannot be accepted as the head, and seed B does not launch.
    - Step 9 is read for gates b / c / d / e, the shallow rows and the rest of gate a.
  - The pipeline's tstar pick (p3a, with the auto-text "accepted as chance") is reported only: p3a was "accepted
    and disclosed, not chance". F19 remains the omni policy of record.

## 2026-10-31 16:15 — step 9 launch: fill, identities, launchers and the relaunch rule (before any step-9 number)

- **Design.** Workflow `wf_b989f5e8-bbd`: four inventories (spec rows from `readout_v1_2.py`, existing rows,
  launch tooling, fill / CPU gates), an opus·xhigh design and an independent fable review. Verdict READY, 0 blocking.
  Its non-blocking notes are applied below.
- **Fill copy** `thresholds_site_v1_2_fill9.json` **0c983169…**, written by `scripts/make_step9_fill.py`. The proof
  is `results/step9/fill_check.json` (STEP9_FILL OK). The diff against v1.2 (5ff06a2a…, never edited) is exactly
  the two pre-registered leaves:
  - `names.tstar` SITE6_tstar → **SITE9_tstar** (TSTAR_RERUN). Condition on disk: 46 SITE6_tstar stamps at
    f996a87d / 7c561db4, 12 SITE9_tstar stamps at the p3b head's 525161a7 / 4f04a278.
  - `gate_a.payload.stage_read` null → `chain/A/gates/p3b.json` (max_stable 135).
  - Every other null stays null. The provenance block stays v1.2's verbatim. `ckpts` keeps `tstar` only.
- **SITE9_new identity.** The frozen file has no `ckpts.new`, so after every SITE9_new / SITE9_newrl row
  `step9_envs.py idcheck` checks the stamp ran `model_28992.pt` (26bef775…, path and sha256), Student-Play, role
  teacher, rc 0, clean, at 525161a7 / 4f04a278. A FAIL stops the queue.
- **Eval env.** `envs/site9_new.site_eval.env` **c515782b…** is `tstar.site_eval.env` plus exactly
  KRABBY_OMNI_OBS_LAYOUT=v2, KRABBY_OMNI_HIST_FRAMES=10 and KRABBY_SITE_CRITIC_OBS=1. `step9_envs.py check` PASS
  proves that delta for every launched scenario's composed env. Every row strips the same 19
  `site_keys.eval_strip_keys()`, and none of the three layout keys is among them.
- **Site-DR report rows** (PLAN Gates, report only, SITE9_new es1–2). `manifests/site_sitedr.spec.yaml` →
  `scenarios_site_sitedr.yaml` **0fdd8b4e…**: the two primaries plus exactly `step6_envs.SITE_DR` (8 keys). That is
  4 rows; PLAN's "≈ 6" assumed 3 primaries. Only `step9_envs.py sitedr` reads them.
- **Launchers** (the 2026-10-29 like-for-like rule, extended to the rows it did not name).
  - Unchanged from that rule:
    - site rows: es1 `site_row.sh --banks`, es2 `site_row.sh`;
    - suite: es1 `--banks`, es2 crash only, both with `--trained-categories stand,fwd,side,back,diag,turn,move_turn`;
    - field_light: `site_row.sh`;
    - field_hard: `gate_row.sh`.
  - New:
    - ring_obst / field_turn: `gate_row.sh`, both teachers;
    - side22 (SITE9_new only; gate a reads the new teacher's FAST/FAST): `gate_row.sh`;
    - new suite_flat validity twins: `gate_row.sh`;
    - es3–4 primaries and twins: `site_row.sh`, no recorder args;
    - _sitedr: `site_row.sh` (crash recorder).
  - Banks are recorded at es1 only.
- **Relaunch rule (PLAN deferred 9, fixed now).**
  - The PLAN step-9 class check relaunches SITE9_new trench es1, ledge_down es1 and field_hard es1 under the
    separate name SITE9_newrl, with the same launcher and arguments.
  - T*'s three class checks are already on record (`r4/classes.json`; trench BITWISE; ledge_down digest-equal).
  - The original slot row counts.
  - A relaunch that differs from it by more than 0.04 on completion or completed_and_crossed is disclosed beside the
    gate it touches.
  - If it would flip a gate verdict, that decision row is reported as process-state-sensitive and the user decides.
- **Order** (a reorder only, against PLAN_rev1 R9; nothing added or dropped):
  1. pre-launch audits;
  2. the SITE9_new canary (`N.site_trench.es1`, then `N.canary`: readout.compare against T*'s existing trench es1 row
     on build, launcher, layers and spawns; a FAIL stops the queue);
  3. the SITE9_tstar remainder (28 rows);
  4. SITE9_new (49 more);
  5. the 3 relaunches;
  6. CPU: gate-d probes, classes, `readout_v1_2.py --gates es12` on the fill, lowband, sitedr.
  - Canary first bounds a failed canary to one row instead of the 28 T* rows a code move would force to re-run.
- **Queue** `scripts/queue_step9.sh` (one Isaac process at a time through `isaac_gate.sh`; MemoryMax 48G; SIGTERM-only
  timeouts at 2400 s).
  - Pre-launch adds `scripts/build_check.py`: the live code_sha / eval_sha must be the p3b head's and the tree clean.
    It read BUILD_CHECK OK at launch.
  - Kit DerivedDataCache stop line raised 80 → **110 GB**: 69 GiB at launch, +0 over the last 24 h of rows, 188 GB
    disk free. A corrupt DDC balloons about 2.4 GB/s and still trips it.
  - Dry run: fail=0, 89 composes OK, 11 present slots skipped, 78 rows to run.
- **es3–4** (decision 3) run as `queue_step9.sh --block es34`, which refuses unless `results/step9/gates_es12.json`
  was read on the pinned fill sha with b == PASS and c == PASS.
- **Gate d disclosure, fixed now.** T*'s reference contrast is recomputed from the fresh SITE9_tstar suite es1 bank.
  T*'s trench / ledge_down banks are bitwise-equal to SITE6, so any move against the SITE6 probes (0.988 / 1.012)
  will be disclosed.
- **Budget** (measured walls): es12 block 78 rows ≈ 4.5–5.7 GPU-h, bringing the campaign to ≈ 40.6–41.8 / 60
  (CHARTER's +11.4–13.9 priced rows at 0.12 GPU-h). es3–4, if allowed, adds +0.4–0.9.

## 2026-10-31 21:05 — step 9 es1–2 gate read: a, b, c, d FAIL, e PASS → not accepted, HALT (user decides)

- **Run.** `scripts/queue_step9.sh` 16:16–21:05 EDT, `QUEUE_STEP9_DONE fail=0` (78 rows + 11 reused slots; 4.8 GPU-h,
  inside the 4.5–5.7 projection; campaign ≈ **40.9 / 60 GPU-h**). Canary OK; BUILD_CHECK OK; every row rc 0; one build
  (code_sha 525161a7…, eval_sha 4f04a278…, clean); SITE9_new ckpt sha 26bef775… on all 42 rows.
- **Gate read** `results/step9/gates_es12.json` (`readout_v1_2.py --gates es12` on the fill 0c983169…; readout
  d9d1ee7e / 7d68db67). Independent fable re-derivation (`wf_2f236baf-4f7`, own code + a fresh `gates_mode` rerun)
  reproduces every value (0 diffs).

  | Gate | new (SITE9_new) | T* (SITE9_tstar) | line | verdict |
  |---|---|---|---|---|
  | a. field_hard es1–4 / field_light / ring_obst / field_turn | 0.895 / 0.99 / 1.0 / 0.98 | 0.8875 / 1.0 / 1.0 / 1.0 | ≥ T* − 0.05 | pass |
  | a. suite track_err back es1 | 0.1348 (ratio 1.135) | 0.0115 (0.989) | worse ≤ 0.0617 | **FAIL** (worse 0.1233) |
  | a. suite track_err fwd / side / diag | worse 0.0479 / −0.015 / −0.006 | | ≤ R 0.0508 / 0.0212 / 0.0291 | pass (fwd by 0.0016) |
  | a. shallow trench / ledge_down d00_03 (completion) | 0.885 / 0.995 | 0.80 / 0.98 | ≥ 0.737 / 0.93 | pass |
  | a. side22 / payload | FAST/FAST / 135 | | / ≥ 135 | pass |
  | b. primaries completed_and_crossed (trench, ledge_down) | 0/200, 0/200 | 0/200, 0/200 | +0.20 | **FAIL** |
  | c. flat-ablation gap | 0 | 0 | ≥ 0.20 | **FAIL** (suite validity OK, −0.0005) |
  | d. scan-saliency contrast trench / ledge_down | 0.685 / 0.701 | 0.988 / 1.012 | ≥ 2 × T* | **FAIL** |
  | e. blocker crash / falls | 0.860 / 0.177 | 0.903 / 0.167 | relative | pass |

  - `Q9 ES34 allowed=no` → es3–4 not run (decision 3 rule). Seed B does not launch (needs a, b, c, e).
  - Relaunch class check: SITE9_newrl trench / ledge_down / field_hard es1 **bitwise equal** to the originals (no
    process-state issue). T*'s gate-d reference reproduces SITE6 bitwise (0.98785 / 1.01217): no reference move.
  - Report-only: secondary terraces completion 0.27 vs 0.36 flagged; rubble success 0.045 vs 0. Site-DR primaries
    0/0, falls 1.0 under nominal and site DR.
- **Decision row (PLAN.md decision rules).** "b fails → no gain over T*: not accepted; CPU diagnosis; record; HALT,
  the user decides." Gate a fails on its own as well (back overshoot, projected before step 9). The head is not
  accepted; T* (F19 p3b model_25992) stays the comparison teacher and F19 the omni policy of record.
- **CPU diagnosis** `wf_2f236baf-4f7` (6 agents: fable re-derivation, curriculum, episodes, perception, options,
  opus·xhigh synthesis) → `results/step9/b_fail_diagnosis.json`, kept files `results/step9/diagnosis/`.
  - **Why b failed: the curriculum never reached the eval band.** Level L sets d = L/9; the primaries read d 0.6–1.0
    (levels 5.4–9: trench 0.31–0.45 m deep, ledge 0.23–0.35 m). Primary levels peaked ≈ 1–2 (≈ 0.06–0.09 m) over all
    14 000 hazard its; at the step-9 head trench 0.58–0.93, ledge 1.81–1.86 (resumes reset levels to U{0..3}).
    Promotion votes form a driftless walk: trench up 0.333 / down 0.350, ledge 0.340 / 0.377 (flat column 0.76 /
    0.19). Up-votes are capped ≈ 0.33 because crossing needs the root ≥ 2.96–3.2 m from a centre spawn, reached in
    0.40–0.45 of episodes under the 4-slot command schedule; training noise (std 0.81) drives down-votes (train fail
    0.42–0.45 vs deterministic eval completion 0.885 / 0.995 at d00_03); each primary gets 1/20 of the columns;
    penalty_site_void ≈ −0.01 / episode vs tracking ≈ 0.79. Plant reach does not bind at the band bottom.
  - **How episodes fail.** Both teachers walk blind into the hazard on the first fwd hold at or above command (new
    0.279–0.293, T* 0.244–0.255 m/s at 0.25), one loaded front foot goes over the void / lower level, pitch reaches
    the 0.5 rad limit within ≈ 0.3 s (trench) / 0.6–0.8 s (ledge); 800/800 primary episodes fall at the hazard ring;
    stop at the rim 1/197 vs 0/199.
  - **Low-band gains (report-only, pilot2_lines).** ledge_down d03_06 0.59 vs 0.29 (+0.30, CI 0.23–0.37; es1 +0.33,
    es2 +0.27) — **real**, not a speed artefact (logit teacher 2.37 ± 0.41 with approach speed in the model; speed
    −0.09 ± 0.19; `diagnosis/speed_confound_lowband.json`). trench d00_03 +0.10 (CI lower 0.037; es1 +0.05) and
    trench d03_06 +0.065 (0.08 vs 0.015) — **marginal**. ledge_down d00_03 +0.015 — noise.
  - **Perception: unmeasured, not shown.** Gate d's contrast falls as the v2 scan moves off its training mean
    (Spearman −0.56 within the suite), so on rows far outside the trained band it reads distribution shift; on the
    trained band (report-only probes, `diagnosis/probes_*d00_03*`) new 0.974 / 0.882 vs T* 0.984 / 1.013. No measure
    shows hazard-specific scan use above T*; no low-band `_flat` twin exists. The REPORT says "unknown".
  - **Blockers.** e passes as parity: both teachers strike blockers with the legs in 86–90 % of episodes, no slowing.
  - **Open items.** `penalty_foot_idle_when_forward` −0.96; recorder hip force > 500 N while raw leg_contact_force
    reads 0 N at the same steps; the frozen ledge attribution rule labels the new teacher's longer survival "not
    hazard-caused" (base 0.172).
- **Options for the user** (HALT; nothing launched):
  1. **close now** (step 10 REPORT / CHANGELOG / LOG / memory, not accepted; 0 GPU-h) — the diagnosis's
     recommendation;
  2. **report-only `_flat` twins of the low-band rows, then close** (8 rows: trench d00_03 + ledge_down d03_06, both
     teachers, es1–2; ≈ 0.55 GPU-h; reading line written here before any number; cannot change a verdict);
  3. **a follow-on campaign on the hazard-curriculum stall** (new PLAN + audit; staged site-stage screen from c6x
     ≈ 8–9 GPU-h fits the 19.1 left; a full gated chain ≈ 21–24 + seed B does not);
  4. stay HALTED and run a lit review on hazard-curriculum stalls first (0 GPU-h).

## 2026-10-31 — user decision 4 on the step-9 HALT: close now (step 10)

- **Decision 4 (user): close the campaign now** (option 1). Recorded as **not accepted**: SITE9_new (seed A p3b
  `model_28992.pt`, 26bef775…) is not a head; T\* (F19 p3b `model_25992`) stays the comparison teacher and F19 the
  omni policy of record; nothing baked, nothing bundled, nothing pushed. No low-band `_flat` twins, no es3–4, no
  seed B, no follow-on launched. GPU total ≈ 40.9 / 60 h.
- **Step 10** (PLAN): `REPORT.md`, `CHANGELOG.md`, LOG, memory, one local commit. Kept as they are: the default-off
  code (site terrain, curriculum, layout v2, site DR, blocker terms), the tooling (readout, probes, recorder,
  queues), manifests and thresholds files, the seed-A lineage checkpoints (in `parkour/logs/rsl_rl/`, unbundled),
  and `results/step9/diagnosis/`. A follow-on, if opened, gets its own campaign directory, plan and audit; its lessons
  are in `results/step9/b_fail_diagnosis.json` (`syn.lessons`) and the REPORT.
- **Erratum to the 21:05 step-9 entry** (found by the close fact-check `wf_2cf70fab-6a2`; no verdict changes):
  - The fwd suite line passes by **0.0029** (R 0.0508 − worse 0.0479), not 0.0016. The 0.0016 came from the
    diagnosis text (`b_fail_diagnosis.json` `der`), which does not match its own inputs.
  - "Both teachers strike blockers with the legs in 86–90 % of episodes": 86–90 % is the crash rate for any body.
    A leg is involved at first contact in 143 / 160 (new) and 152 / 168 (T\*) crash episodes; the chassis alone in
    17 and 16.
  - Reused T\* slots: 11 of the step-9 T\* slots are R4 / R6 stamps (2026-10-29/30, same build), not one; only
    trench / ledge_down / field_hard es1 have T\* class checks. The REPORT lists them.
