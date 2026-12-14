# From-scratch full omni pipeline on the measured leg (A15+B_hw1124) — PLAN (audited, 4 passes; see AUDIT.md)

**Ask (Nick, 2026-11-25):** "lets run a from scratch re-train, the full pipeline on the new geometry".

**Goal.** Retrain every network of the omni policy of record from scratch on plant `A15+B_hw1124`, following the
recipe of record stage for stage (walker, payload, rod-speed DR, rough terrain, depth student, stand nets), with each
stage gated the way its campaign gated it. Then report the new lineage against its gates and against the old nets
running on the same plant.
**Success** = a complete hw1124 lineage (walker head, student, SN/SH), every gate read on the right plant, and every
HALT resolved and disclosed. Whether that lineage is good enough to bake is a separate question: step 9 lays out the
evidence and Nick decides (step 10). A HALT is recorded with its cause undetermined (chance, plant or recipe; one
seed), not as a campaign failure. No bake, push or delete without Nick's yes.

**Fixed inputs.**
- Plant: `A15+B_hw1124` (robot 159 kg vs the record's 230 kg, measured leg, YH8 hip, settled height 0.913 m, stand
  range 0.602–1.289 m).
- Seed 19 throughout (walker and DAgger), as for F19.
- The recipe of record is kept. Constants documented as derived from the plant are re-derived for hw1124, with legacy
  values bit-identical (step 3). Nick's calls (2026-11-25):
  - the apex reward's ground offset becomes plant-derived (−1.05 = −legacy settled root → ≈ −0.90);
  - the p3a stable-at-L height line moves from 0.85 to 0.733 m (the same 0.131 m above the stand floor) wherever it
    is read: Task 4 p3a–p3c, RSD G1's S and N cells, the student prescreen;
  - the lazy TCTL arm runs when G1 calls it due;
  - the stand controls Z1 and A-mask s17 fall to their floor terms;
  - RSD G1's top nominal cell is T*'s own max-stable level (F19's was 135 kg);
  - the RT pick uses slopes and ledge_down at whatever bands the re-freeze gives them;
  - an RT G FAIL or an empty pick pool falls back to TDR as the teacher for the student and stands. The student then
    follows the record's TDR-student recipe (TDR's own stage env, field terrain);
  - the stand port leaves ground starts out (ground share 0 in the recipe; ground K3 cells are report-only).
- The sim stays force-free (Nick's call for the stand fine-tune; force-aware training waits on the MEAS f1 bench
  test). The resulting nets will use rod forces well above 500 N (statics: six-foot stance 0.49–0.69 kN, tripod
  1.55–2.0 kN). This is reported, not gated.
- Payload levels stay in absolute kg as recorded (90 kg hard, 180/270 ceilings). On hw1124 these are 0.57× and 1.13×
  robot mass (record 0.39× / 0.78×); the report discloses it.
- Branch `robot-stand-network-retrain`, local commits only.

## Shape (scope A, default)

| # | Stage | Recipe of record | Budget (wall) | Gate (vs this run's own predecessor, same plant) |
|---|---|---|---|---|
| 1 | s1 → c4 → c5 → c6 → c6x → p2a → p3a → p3b → T* | Task 4 `pipeline.yaml` (F19 overlays verbatim), new run `H19` | ≈ 25–32 h | thresholds v1.2 floors (h_meas line 0.733) + paired 0-kg check; T* by the coded rule |
| 2 | TDR | T* + 3000 its, `KRABBY_DR_ROD_SPEED=0.6:1.35:12000`, 256 envs; lazy TCTL (T* + 3000 its, no DR) when due | ≈ 1.3 h + rows ≈ 3 h (+ TCTL ≈ 2.5–4 h) | RSD G1 as `rsd_lib.g1_decide` computes it: S + N + R + trig + A, vs hw T* (and TCTL for A); top nominal cell = T*'s max-stable level |
| 3 | RT | TDR + 1010 its on `RT_train.env` (plant and PYTHONPATH swapped); candidates +509 / +1009 = the seed-19 half of the record's short-arm pool (its seed-20 arm left out) | TDR es3 kind rows ≈ 1–2 h + ≈ 0.7 h + rows ≈ 3 h | RT G + R with the thresholds re-frozen from H19's TDR by `make_thresholds.py` (the RT campaign's own rule); pick by the short-arm rule on slopes and ledge_down at their re-frozen bands; G and R decided on fresh confirm rows (es5–8, with TDR's fresh rows) |
| 4 | Student | distilled from the RT pick on the RT mix (on the TDR fallback: from TDR on its own stage env), 5000 its, 192 envs; selection as P2 | ≈ 15 h + sel ≈ 4 h + rows ≈ 3 h | selection's teacher block as coded; N on P2's rows (field_hard es9–12, field_light L000 and ×0.7 L090 es9–10) with the RT pick as comparator; slopes / ledge_down b2 retention vs the teacher reported as WATCH |
| 5 | SN → SH | DAgger beside the RT pick (SN 4000 its; SH 5000 its warm-started from SN, deadband 0.25, trim branch) | ≈ 7 h + control rows ≈ 1 h | SN G1–G5 / SH K1–K6. Every control runs on hw1124 beside the RT pick: REFS, HOLD, R (run as R_h at the hw settled height), lazy R_h. Z1 and A-mask s17 → floor terms. K3 gates the 0.635 m top only (D17). The record's re-anchor rules unchanged |

Total ≈ 65–80 h of wall-clock (about 3–3.5 days), plus about half a day of prep and the dry pass. The Task 4
pipeline's own student and stand stages beside T* are skipped: the record's student and stands sit beside the
rough-terrain head, so nets beside T* would be superseded at once.

**Scope B (alternative):** run the Task 4 pipeline only, to the F19 shape (T* + student + SN/SH beside T*), with
TDR/RT as a follow-on. That is about 45–55 h, saves roughly 15 h, and does not produce a counterpart to the current
record.

## Steps

0. **Pre-register.** Write CHARTER.md (decisions, pins, HALT log) and this PLAN, then commit locally before any number
   exists. **[main · opus·medium — record text]**
1. **Spec.** Create a new spec `pipeline.yaml` in this dir:
   - copy Task 4's spec with `plant: A15+B_hw1124`, carry env `KRABBY_PLANT=A15+B_hw1124`, run `H19` (seed 19 / 19);
   - stages end at `tstar`; give it its own lock file, which also pins the hw1124 USD, `facts_hw1124.json` and the
     leg-geometry modules;
   - amend the h_meas line to 0.733 m as a thresholds amendment, and point every reader of those lines at it (Fixed
     inputs);
   - run `check` and `gen --check`, then `lock` (after step 3's code changes).
   Task 4's own files are not touched. **[sonnet·high — config from a precise spec; `check` validates]**
2. **Launch hygiene.**
   - Make every launcher import this worktree, not main: cherry-pick cd29c2f7 (all nine systemd launchers), give
     `distill.sh` the worktree PYTHONPATH, and in every RSD, RT and P2 env file swap `KRABBY_PLANT` and PYTHONPATH
     together. Main has no `A15+B_hw1124`.
   - Add a realized-plant stamp, read in each child after plant activation, to every launched process: train, gate
     row, distill, DAgger (incl. `SN_PLANT`), stand rows. It records plant, USD path, `LEG_GEOMETRY`, hip actuator,
     spawn z and every import root.
   - Readers and report tools (gate_read, sh_read, sn_calib, payload_read, report) take the plant from each stamp's
     run_meta and refuse a mismatch. `payload_read` takes robot mass, rated loads and caps from the plant.
   **[sonnet·high — small code; the dry pass checks it]**
3. **Plant-derived constants and stand port.**
   - `GROUND_OFFSET_FROM_ROOT_M` becomes −(the plant's settled root height above the surface): ≈ −0.90 on hw1124,
     −1.05 legacy. Port the eval harness's −1.05 non-mesh fallback with it, from one source for the settled height.
   - Port the stand table and random-fold starts to the measured leg. Re-derive the leg-dependent constants (table
     command margin, K3 command offset, belly clearances) from the hw plate and pivot rather than copying them.
     Remove the walk-only override, so the recipe's start shares apply.
   - Let `sn_table_test` / `sh_table_test` accept hw1124. Re-derive the stand eval rows' hold heights and bins from
     `facts_hw1124` (walk level 0.9134).
   - Legacy behaviour stays bit-identical (unit tests).
   **[opus·high — cross-module geometry that can fail quietly; ✓ fable·high fresh-context review of the diff]**
4. **Post-T\* chain.** Build one detached queue, following the GPU-queue-chaining rule: TDR → TDR rows (→ lazy TCTL if
   due) → TDR es3 kind rows → re-freeze the RT thresholds → RT → candidate rows → pick → confirm rows → distill →
   selection → student rows → SN → SH → stand control rows → stand rows.
   - Use the RSD, RT and P2 campaigns' own launchers and readers, parameterized by this run's heads instead of their
     hard-coded T* / TDR_CK / c1.
   - TDR and TCTL continue H19 T*'s own stage env plus the DR knob, generated from that stage, not from edited copies of
     the record's env files (which encode F19's p3b, payload 0:180). RT_train and the distill envs inherit it.
   - Every gate and control is computed on this run's own hw1124 stamps. Legacy-plant stamps never serve as a control
     or comparator, and the readers refuse them.
   **[opus·high — orchestration and decision rules]**
5. **Dry pass** (split, D16). Task 4's `dry` mechanism for stage 1 runs before step 6. Once T* exists, a short
   post-T* dry runs before step 7: 20-iteration stand-ins (distill 50), one row per family, every branch forced,
   reader verdicts injected. Together they must show:
   - every process stamps `A15+B_hw1124` + `hw_2026_11_24` + this worktree's import roots;
   - a planted foot reads ≈ 0 m in the apex term on hw1124 (legacy unchanged). s1's per-term reward income over its
     20 iterations is reported beside F19 s1's (a read, not pass/fail);
   - every gate reader returns a verdict, and reader outputs name hw1124: sh_read emits 0.9134 / 0.602 / 1.289, K5
     rows command 0.9134, payload_read uses 159.3 kg and the YH8 rating, and the Task 4, RSD G1 and prescreen readers
     apply the 0.733 h_meas line;
   - the payload, DR and RT knobs reach the env (realized values read from params/env.yaml, not only "set");
   - the SH trainer's realized start-kind and pose shares match the recipe's;
   - `sh_table_test` with R_h alone on the ported gated cells reads STOOD ≥ legacy R_h's same-top value − max(5 pp,
     2 SE), with falls reported beside legacy R_h's. A miss stops and asks (a recipe question, not a bug);
   - each conditional branch runs once, forced as Task 4's `TP_DRY_INJECT` does, with its stamps asserted: the lazy
     TCTL, the G1 verdict paths, the RT pick and confirm rows, the RT G FAIL → TDR fallback through distill →
     selection → SN, the lazy R_h and the re-anchor reads.
   **[main · opus·medium — reads the asserts; GPU ≈ 5–6 h, as Task 4's dry pass took]**
6. **Run stage 1** (`pipeline.py run --run H19`). **[main · opus·medium per HALT read; GPU]**
7. **Run stages 2–5** (the step-4 queue). **[main · opus·medium per read; GPU]**
8. **Zero-shot control** (report-only). Run the record's c1, C1S and SH_RT on `A15+B_hw1124` on the same suite, world
   and stand rows. Launch them the same day as the matching H19 rows, or double-launch them (the eval class rule).
   This is the floor for "keep the old nets on the new leg". On terrain rows the old nets also see a height-scan
   baseline shifted ≈ 0.15 m, so a gap partly measures being off-distribution. **[main; GPU ≈ 4 h]**
9. **Report.** REPORT.md covers:
   - per-stage gates, HALTs and resolutions;
   - the new lineage vs the zero-shot control per row (same plant, same rows): non-inferior by max(0.05, 2 SE) or
     not;
   - vs the record on its own plant (cross-plant, descriptive only);
   - actuator rod-load distribution while walking and standing (`payload_read actuator`, hw linkage, mass and
     rating; report-only);
   - one-seed, force-free and payload-ratio disclosures.
   Commit, then notify Nick and the build host. **[opus·high — the synthesis Nick acts on; ✓ fable·high number check]**
10. **Bake decision.** **[you]**

## Rules

- **HALTs:** decide, record, notify (standing rule), so the GPU never idles on a pending read.
  - A capability HALT on a training stage (c4 onward, incl. SN/SH after the re-anchor rules; RT G has its own rule
    below) is resolved by
    `--accept-chance`. The CHARTER gets the numbers and "cause undetermined: chance, plant or recipe (one seed)", and
    the run continues with that head. A healthy legacy run trips at least one recommended-set line with probability
    ≈ 0.71 (thresholds v1.2 run_union), so a miss alone says nothing about the plant.
  - INVALID / GUARD / INFRA / DRIVER / CRASH: fix the cause, `--retry`. `--amend` moves a bar: only on Nick's yes.
  - G1 not PASS: TDR still feeds RT and the verdict is disclosed, unless its N or R part fails.
  - RT G FAIL (NOT_ACCEPTED) or an empty pick pool: TDR becomes the teacher for the student and stands, disclosed;
    the student follows the record's TDR-student recipe (selection and N as coded, terrain WATCH dropped). RT HALT_R
    from the R tracking lines the record overruled (track_err, yaw; G passes) is accepted, as the record did.
  - **Stop and ask** on:
    - any s1 gate FAIL, `dead_walker` or `collapse`;
    - a G1 N or R failure, or G1 EXTEND (outside the budget);
    - RT STOP-0 (0 or 1 gated kinds), or slopes or ledge_down not gated;
    - an RT HALT_R that includes any other R line (completion, solved kind, survival, move_turn, side22);
    - T* with no eligible head, or stable below 90 kg;
    - a student selection HALT, or any verdict `continue` refuses to accept;
    - a projected total past 90 h.
- **Thresholds:** v1.2 (with the h_meas line at 0.733 wherever it is read) and the RSD lines stay fixed bars calibrated on the 350 lb
  legacy plant. A miss reads "below the record's bar", cause undetermined. The RT bands are re-frozen from H19's TDR
  by the RT rule.
- **Early read:** the s1 gate at ≈ 2.5 h is the first evidence that the recipe forms a gait on this leg.
- **One Isaac process at a time:** the GPU is busy for about 3–3.5 days; the queue's Isaac-busy check holds other jobs
  out.
- **Memory caps** on every launch (systemd MemoryMax). Never `play.py --video`.
- **No bake, push, delete or `policy/` write** without Nick's yes.

## Premises

- P1 (untested): the recipe of record, with its plant-derived constants re-derived, forms an omni gait on the measured
  leg (belly 0.15 m lower, toe reach 0.15 m wider, 159 kg). Checked by the s1 / c6x / p2a gates; any s1 FAIL stops.
- P2 (known false for hardware): force-free sim. The nets are kinematic references for the measured leg until the
  force test exists.
- P3: the stand-start port places legs correctly. Checked by its unit tests, the fable review, and the dry pass's
  start-share assert and R_h table test.

Left out (say if you want them): a second seed; videos (they come after a bake); the ground-start port (Nick,
2026-11-25: a ground get-up stays a follow-up).
