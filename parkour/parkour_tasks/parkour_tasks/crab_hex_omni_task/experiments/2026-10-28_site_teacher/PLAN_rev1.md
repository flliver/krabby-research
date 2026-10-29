# Construction-site teacher — PLAN Revision 1 (2026-10-29, after STOP 1)

> **What this is.** An amendment to `PLAN.md`, not a rewrite. Everything in PLAN.md stays in force unless the
> table "What this revision changes" says otherwise.
> **Status.** APPROVED by you 2026-10-29 (Q1 a, Q2 no window, Q4 a, Q5 a; CHARTER). Audited in 3 passes (the cap; see Audit trail); R0 was folded in
> after pass 2 and audited in pass 3. Settled 4 applies. No GPU until you decide (U1).
> **Size.** 13 steps (R0–R11 and R3b), one product-code change, one 2000-iteration pilot, then PLAN steps 8–10.

## Audit trail

- **Pass 1 (2026-10-29; two independent auditors, opus and fable; 9 blocking findings).** Fixed 9, rejected 0.
  Overlapping findings were merged: F2 and B1 (T3 confounded by the blocker-level climb); F1 and B2 (T1).
  - **F1, B2.** T1 is now in metres of the primary hazard, above pilot-1's realised geometry by one B4 level. Both
    kinds are required; one kind is a stop-and-ask. The slope branch is dropped. Replayed on pilot-1
    (`scripts/fix1_slope.py`): the 1000-it slope reaches ≥ 5e-4 in 26 % of windows on ledge_down (max 7.6e-4).
    T2's level escape is in metres too.
  - **F2, B1.** T3 is read within matched (kind, level) bins. The two missing decision rows are added, plus a
    catch-all.
  - **F3.** A CPU M1 re-sort estimate is checked before the spec re-lock. The `--accept-chance` resume remedy is
    replaced.
  - **F4.** The `SITE9_tstar` remainder moves to after seed A's p3b 0-kg PASS, immediately before step 9.
  - **B3.** C6 is split: (a) the M-form replay is binding; (b) the vote-share clause gets a truth table and a
    synthetic stream. The step-8 early read's form is stated.
  - **B4.** T4's denominator counts only commands that point at the blocker. A T4 miss is a stop-and-ask after a
    CPU replay. HALT is kept for a defect.
  - **B5.** The step-8 early read now has a fall-rate line, as a stop-and-ask. There is a CPU prior from F19's p2a
    tfevents and a new question (site DR in pilot-2; now Q4).
- **Pass 2 (2026-10-29; two independent auditors, opus and fable; 9 blocking findings).** Fixed 9, rejected 0.
  Overlapping findings were merged: A2-1 and P2-2 (T3 bins unreadable under B2); A2-1 and P2-1 (V).
  - **A2-1, P2-2.** T3 now reads three level bands (0–2 / 3–5 / 6–9) in its 500–1250 vs 1250–2000, with ≥ 20 ends
    per band. "No band qualifies" reads UNREADABLE (report), never "below half". Checked on the auditors' B2 column
    model (`results/replan/scripts/fix2_checks.py` → `fix2_checks.json`): at fall rates 0.09–0.45, at least one
    band qualifies in 400 / 400 runs. Expected band means per window are 18–77 / 41–81 / 47–108 ends.
  - **A2-1, P2-1.** V is read on T*'s es1 blocker row at the new code_sha (the obedient reference), not on
    pilot-2. It is one-sided: V < 0.80 can excuse a failing R2 but never voids a passing one. A row "R2 met →
    continue on the blocker axis" is added.
  - **A2-2.** Confirmed in `pipeline.py`. `--amend` re-gates the recorded head (3066-3079, 1967-1970). A manual
    stop leaves a head off the planned iteration, which raises a DRIVER HALT (1984-1988). A re-lock mid-chain
    GUARD-halts (1799-1805). So there is no in-chain resume with a changed overlay. The early read is now record and
    ask only, and a kill is priced as losing the site stage. R7 now sets M1 with a 0.2 margin. The LIVE-transient
    remedy is a stop and ask, with no in-chain lower-cap remedy.
  - **A2-3.** R4 now reads the share of moving holds with tracking ratio < 0.10 (a stop). T* reads straddle 0.244 /
    0.250 and ledge_up 0.169 / 0.172 (SE ≈ 0.02). A full refusal of every hold below 0.5 reads 0.51 / 0.51 and
    0.69 / 0.67, that is +0.26 and +0.50 (`fix2_checks.json`). The line is ≤ +0.10.
  - **A2-4.** T1's line is now the larger of today's metres and the p95 of a null replay (no skill gain) run before
    the freeze. A mechanism line M is added. A T1 miss now reads "no skill gain under v1 in 2000 its" (M met) or
    "the mechanism fails" (M missed). Both are a stop and ask; the gate-b forecast is dropped.
  - **P2-3.** PF2 moves to R3b, after CPU acceptance and before T*'s rows. A PF2-forced fix then costs no GPU rows.
  - **P2-4.** The stall rule's level clause is in metres, at the old-ladder metres of level 2.0 per kind. C6a's
    pilot-1 replay is unchanged by construction.
  - **P2-5.** The per-kind total-fail clause is dropped from the early read. crab_failure_flat ≥ 0.34 is the one
    pre-registered fall line.
- **Literature integration (R0), 2026-10-29.** Review and probes G, K, F folded in: a decision per recommendation,
  one effective-command tensor in B1, a critic group, the rec-4 read-outs, a new Q5. Audited in pass 3.
- **Pass 3 (2026-10-29, the cap; two independent auditors, opus and fable; 6 blocking findings).** Fixed 6,
  rejected 0. No finding overlapped another.
  - **P3-1 (opus).** V read on T*'s rollout was C3's v1 share by construction (0.856–0.869, `probe_graded.md:153`),
    so it could never read < 0.80. V is now read on pilot-2's own es1 blocker row, over its crash episodes only (GB
    trigger at the onset of the TRUE run containing the first crash). A Q5 pre-approval acts only on "R2 below half,
    V ≥ 0.80", never on R2 alone.
  - **P3-2 (opus).** The T1 null fall model is pinned in `pilot2_lines.json` before it runs: flat share 0.227
    hazard-independent at a uniform time, the rest a localised rim fall that always votes down, fail versus depth
    linear from the flat rate at B4 level 0 to pilot-1's pooled rate at its mean realised depth. A model fitted to
    pilot-1's whole-run rings (trench 0.560 → 0.555, `diag/curriculum_verify.md:20`) is about flat at or below
    B3loc's F\* and would not sink.
  - **P3-3 (opus).** Mechanism row (c) now says the replay that failed (`CHARTER.md:38-42`) was the angular-rate
    impact termination; blocker-contact termination and a cost critic were never replayed; only termination changes
    B2–B4's denominators (OA §6). The Q5 verdict is unchanged.
  - **P3-4 (opus).** Q5(c) is labelled as reopening U4 / settled 5 (cap 60), as Q1 is for settled 10.
  - **P3-1 (fable).** A precedence sentence heads the STOP 1b decision table: stop-and-ask and HALT rows act first;
    C1–C7, neutrality, T4, R1, R4 and the T1 rows override "R2 met".
  - **P3-2 (fable).** T3 "rising" is now > +max(0.05, 2 · SE_diff), SE_diff from the same qualifying bins; the
    full line ≤ −0.05 is recorded with its SE. At crash ≈ 0.5 and the `fix2_checks.json` band counts, SE_diff is
    ≈ 0.04–0.05, so the old half line (0) was the null mean and read "rising" in about half of no-change runs.

## Context

- **STOP 1 fired** (`CHARTER.md:256-273`, `results/stop1/stop1_read.json`). Pilot (T* + 2000 its on the site
  mix, obs v1) vs T*: primaries 0/200 vs 0/200, scan-ablation gap 0.0, saliency ratio 1.01, field_hard 0.935 vs
  0.87, blocker crash rate 0.916 vs 0.905. The blocker stop-and-ask fired.
- **Diagnosis** (`results/stop1/diag/SYNTHESIS.md`, `CRITIC.md`): three real causes, no read-out bug.
  (1) The blocked-path slack probes 1.5–2.8 m out, so it is off at contact: blocked on 6–8 % of crash body-steps,
  its trigger inside the v1 scan on 3–6 % of blocked steps, no latch, no yaw twin. (2) The CROSS rule's break-even
  fall rate (0.25–0.28 for R ≥ 4 m) equals the flat fall rate (0.227), and level-0/1 pits, straddle, trench and
  terraces fail 0.43–0.66 of episodes. (3) The eval band (d 0.6–1 = levels 5.4–9) is 4–5 levels above training.
  Step 8 as specified is a predictable HALT after ≈ 34–36 GPU-h. p3a / p3b also restart terrain levels.
- **Probes** (`results/replan/probe_slack.md`, `probe_curriculum.md`): a kind-raster corridor (GB) is TRUE on 0.96
  of crash body-steps (today 0.06–0.08) with no false positives (B1). A localised fall rule (B3loc) lifts the
  break-even to 0.34–0.56 (B3). A piecewise bottom rung keeps every d ≥ 0.6 layer byte-identical (B4). Levels
  restart at U{0,1,2} in every stage process (M1).
- **Literature (U5): done (R0)**, with probes G, K, F (`probe_graded.md`, `probe_stand.md`, `probe_force.md`).

## Settled by you (2026-10-29; not reopened here)

- **U1.** Route: full re-plan first. This revision is written and audited, then you decide. No GPU until then.
- **U2.** Add report-only trench / ledge_down rows at d 0–0.3 and 0.3–0.6. Manifest addition; gates unchanged.
- **U3.** Gate e stays as frozen: the robot must stop in about 89 % of the blocker row's approaches, turn-in-place
  holds included.
- **U4.** The GPU cap stays 60 GPU-h.
- **U5.** A literature review on obstacle avoidance is part of this planning.
- PLAN settled 1–10 stay in force. Settled 10 (the +3000 extension) is asked again in Q1, because the cap now
  needs it dropped.

## What this revision changes

| PLAN.md / CHARTER item | In Revision 1 |
|---|---|
| Settled 1–9 | unchanged |
| Settled 10, and the CHARTER pre-pin entry that applied the +3000 extension unconditionally (`CHARTER.md:224-231`) | **Q1 (yours).** Recommendation: drop it (Budget) |
| Step 2 ladder table, values at d = 0 | replaced below d 0.6 by the bottom rung **B4** (knob). d ≥ 0.6 byte-identical |
| Step 3 CROSS / VOID demotion | replaced by **B3loc** (knob) |
| Step 3 blocker promotion ("not failed and no crash") | replaced by **B2** (knob): crash no longer votes |
| Step 3 "kinds start at levels 0–2" | kept for the site stage; p3a / p3b start at U{0..9} (**M1**) |
| Step 4 blocked-path slack geometry, and "computed from the height field" | replaced by **B1** (kind raster, corridor, latch, yaw twin, one effective-command tensor) |
| CHARTER 2026-10-28 "Slack envelope" (`CHARTER.md:53-55`) | **reversed** (B1) |
| Step 4 doses (VOID −1.0, BLOCKER −0.5, CRASH_N 50; 5 cm term and impact termination off) | unchanged (recs 2–3) |
| Step 5 (layout v2, site DR), step 6, history rule (10 frames) | unchanged; + a critic-only group in the v2 chain (rec 7) |
| Step 7 STOP-1 read | done (fired). Its successor is **STOP 1b** on pilot-2, with a new lines file |
| `thresholds_site_v1.json` `stop1` block (stall rule, re-plan rule) | not edited. Later reads use the re-specified monitors |
| Step 8 spec `chain/pipeline_site.yaml` | three knobs in the site overlay, M1 for p3a / p3b, the critic knob from s1, site length per Q1, an early read (one stop-and-ask fall line), re-lock at the new code_sha |
| Step 9 rows | + U2 rows (report-only). T*'s rows re-run as `SITE9_tstar` (the one pre-registered edit, `CHARTER.md:173-174`) |
| Gates a–e, confirmation, replication, decision rules, primaries, secondary report rows, pairing rules | **unchanged** |

Nothing here overrules a frozen gate.

## Literature (U5) and the mechanisms weighed

**R0 is done:** `lit-review-obstacle-avoidance.md` (12 / 12 claims held; cited OA §n [ref], main body only).
What bears on the design:

- No source trains a velocity walker with a latched, predicate-gated zero target; gate e's 89 % is uncalibrated
  (OA §3, §11 [15, 16]).
- Under tracking, a contact penalty settles on a compromise unless pushing stops paying (OA §2 [1]).
- Impacts are banned by termination or a cost critic at a target rate, not a weight (OA §6 [45, 50, 51]).
- Safety practice: a stop field from stopping distance, an outer slow-down field, a time debounce, a swept yaw
  footprint (OA §4 [25–28, 36, 37]).
- Refusal usually sits in a separate layer (OA §7 [5, 41]). Over-refusal is measured by false-safe / false-unsafe
  (FS / FU) and per-approach outcomes (OA §8 [64, 65]).
- Stacks signal standing in the observed command at 2–10 % shares (OA §3 [20–24]). Reward on unseen state belongs
  to the critic, never to an input the student must copy (OA §9 [67–69]).
- B2, B3loc, B4 and M1 agree with the literature (OA §10 [49, 71, 1, 2, 70]).

**Mechanisms re-weighed.**

| Mechanism | Literature | Probes and campaign | Verdict |
|---|---|---|---|
| (a) penalty + latched slack target (GB) | no precedent (OA §3) | every C3 line met (probes S, G); stop − push +1.13 to +1.21 per s; a quiet stand beats a march (one tensor, probe K) | **B1** |
| (b) graded two-field, debounced | the published shape (OA §4) | four variants fail C3: crash body-steps 0.82–0.88, stop − push +0.47 to +0.52; FS 0.02–0.04 → 0.12–0.20; exposure 0.45–0.50 vs 0.53–0.59 (probe G) | rejected (rec 1) |
| (c) CaT termination or a cost critic | the field's ban (OA §6) | the angular-rate impact termination failed its replay (`CHARTER.md:38-42`); blocker-contact termination and a cost critic were never replayed; termination (not a cost critic, OA §6) would change B2–B4's denominators; either is a second code move | Q5 |
| (d) goal targets | +140 % obstacle size (OA §2 [1]) | changes the command term gate a and every T\* pairing rest on; settled 8 | not chosen |
| (e) shield before the frozen teacher | dominant: REASAN's shield 90.5 / 81.9 % (OA §7 [41]) | gate e judges the teacher alone; settled 8 | later layer (rec 10) |

**The ten recommendations (OA §12).**

| # | Recommendation | Decision | Why |
|---|---|---|---|
| 1 | two-field B1 | reject | row (b). The latch is 0.08–0.11 of GB's TRUE steps; it covers knees still pushing beside the chassis, which a debounce drops (4300–5500 vs 1300–1470 uncovered moving crash body-steps). False-safe binds under gate e (U3) |
| 2 | tibia charged by force | reject | probe F: equal to the indicator where GB acts; worse on GB-missed steps, turn holds and 50–150 N contacts (gate e counts them). The site term already carries the tibia (0.82–0.86 of its mass); ungated (as in `reward_collision`) a tibia term over 50 N fires on 0.20–0.39 of hazard-row steps |
| 3 | approach / TTC term | defer (shelf, two-field only; C_link reject) | probe F: the root is stalled at contact; +0.12 to +0.30 per s before contact on GB's +1.33 |
| 4 | over-refusal metrics; anti-over-reaction term | metrics adopt (STOP 1b report; C3); term reject | where the predicate is FALSE a stop costs 1.32–1.49 per s (`diag/SYNTHESIS.md:38`). The STOP-0 3× replay cannot rank blocker terms (0.89–0.90 of completed episodes crash; probe F §5); C3 and the labels replace it |
| 5 | constraint formulation as the FAIL remedy | Q5 | a second code move |
| 6 | curriculum additions | B2 / B3loc / M1 kept; density ramp already in; EMA → Q2; aimed share and restarts reject; sampler defer | the blocker ladder ramps count and size with d (`site_terrains.py:47-49`); B2 lets columns climb it. Crashes do not end episodes: 0.35–0.55 of pilot blocker episodes crash (`diag/blockers.md` §3d). An aimed share changes every column's command RNG (B3_plan's gate-a risk) |
| 7 | predicate to the critic, never the latent | adopt (critic group, below) | probe K §4: actor input and v2 record unchanged; the 20 reserved channels feed the actor's priv_encoder, which priv_reg pulls toward proprioception (OA §9 [69]). Off in pilot-2: T\*'s 512 × 1149 critic would need a pad shim; trigger inside v2 (C3) |
| 8 | stand signal | defect fix adopt (B1); stand income reject | B1 "one tensor"; a stand income repeats p2s (field_hard 0.8125 → 0.6175) |
| 9 | swept yaw | reject | 0.54–0.79 of turn-hold crash body-steps vs GB's 0.95–0.96, so (a) falls to ≈ 0.91 (probe G §3) |
| 10 | shield; interface spec | shield defer (later layer); spec recorded | T\*'s stop from 0.21–0.24 m/s: p90 0.067–0.074 m, 0.48 s (probe G §5), so GB's 0.5 m lead is perception lead. Reaction lag and 0.25 m/s headings at 0 / 180 kg: deferred (≈ 0.05 GPU-h) |

## The site-task redesign: one product-code change

One code_sha move. Every behaviour sits behind a knob whose blank value runs today's code path bitwise. The knobs
need the existing parents (`KRABBY_SITE_SLACK=1`, `KRABBY_SITE_PROMOTE=1`) and are refused without them.

| Item | Knob (blank = today) | Armed value | Files |
|---|---|---|---|
| B1 blocker incentive | `KRABBY_SITE_SLACK_GEOM` | `corridor` | `site_task_math.py:66-80,174-221`, `site_rewards.py:249-291`, `site_task_knobs.py:92-124` |
| B1 half-width | `KRABBY_SITE_SLACK_HALFW` | 1.4 (1.2 = fallback GA) | same |
| B2 + B3 promotion | `KRABBY_SITE_PROMOTE_RULE` | `loc` | `site_task_math.py:112-155`, `omni_parkour_event.py:528-641` |
| B4 bottom rung | `KRABBY_SITE_LADDER` | `b4` | `site_terrains.py:110-139,224,320` |
| M1 level carry-over | `KRABBY_MAX_INIT_TERRAIN_LEVEL` | 9 | omni / site env cfg (`default_cfg.py:48` holds 2) |
| Critic group (rec 7) | `KRABBY_SITE_CRITIC_OBS` | `1` in every v2 chain stage from s1; blank in pilot-2 | omni env cfg obs groups, agent `obs_groups`, `experiments/tools/run_phases.py` EVAL_CARRY |
| Telemetry | on with its parent knob | — | `omni_exposure.py:686-736`, `omni_parkour_event.py:634` |
| Eval strip list | — | + SLACK_GEOM, SLACK_HALFW, PROMOTE_RULE, MAX_INIT (15 → 19 keys) | `site_keys.py:18` |

`KRABBY_SITE_LADDER` is terrain geometry, like `KRABBY_SITE_DIFF`. It is not stripped from eval rows, and the
U2 rows set it. The critic group holds the raw, latched and yaw flags and the nearest blocker distance clipped at
2.5 m (mirror-invariant). It needs no parent (constant without the slack), is carried because the load is strict
(`actor_critic_with_encoder.py:261-262`), records its width, and moves eval_sha with code_sha (`CHARTER.md:30-32`).

### B1. Blocker incentive (probe S, geometry GB)

- **Planar corridor.** It runs along the command, from the chassis edge 0.356·|ĉx| + 0.610·|ĉy| out to the knee
  ellipse + 0.16 m dilation + 0.5 m lead. The knee ellipse is 0.70 × 1.23 m (tibia-origin p99 over 1.16 M samples).
  Half-width 1.4 m. Samples every 0.08 m on the kind raster, blocker kinds 7 / 8 only. Active when |cmd_xy| ≥ 0.05.
- **Latch.** Per env. Set by a raw hit. Cleared at the next command resample, when |cmd_xy| < 0.05, or when no
  blocker cell lies within 1.96 m of the root.
- **Yaw twin.** When |wz| ≥ 0.05 and a blocker cell lies within 1.61 m of the root, the yaw-rate target is 0 and
  the facing error reads 0. `track_ang_vel_z_exp`, `reward_yaw_progress` and `reward_tracking_yaw` move from
  `SLACK_KEEP` to a yaw swap set. Each yaw twin is bitwise its original on unblocked rows.
- **One effective-command tensor (probe K; rec 8).** Columns 0–1 zeroed when planar-blocked, column 2 when
  yaw-blocked; every twin reads it. Today column 2 keeps the raw wz (`site_rewards.py:265-274`), so in yaw-blocked
  turn holds the `_cmd_gate` twins charge a six-foot stand 0.4 per s and a march beats it by 0.09–0.12 per s. The
  facing twin intercepts `get_term(..).heading_target` (`site_rewards.py:290-291`). The clock pair stays raw
  (≤ 0.002 per s). Expect a march in place, not a statue: T\* marches at a zero command under the same margin.
- **Kind raster, not height.** A height-threshold version fires on straddle in 40–75 % of moving steps at 0.5–0.6 m,
  and on ledge_up / terraces at 0.3 m. PLAN step 4's "computed from the height field" is re-worded to "computed
  from the kind raster".
- **Reversal.** The CHARTER 2026-10-28 entry kept the FK toe envelope (1.43 × 2.24 m) because it "can only make
  stopping earlier, never a crash". The probes start beyond the scan and switch off at contact. Reversed.
- **Doses unchanged** (recs 2–3). −0.5 gives a stop margin of 1.13–1.21 per s at contact; −1.0 adds margin only on
  the ≈ 4 % of crash body-steps GB misses (≈ 0 → +0.30 to +0.54 per s, probe F).

| Probe S number (pilot es1 / T* es1 / T* es2) | Today | GB |
|---|---|---|
| crash body-steps TRUE | 0.063 / 0.079 / 0.075 | 0.961 / 0.963 / 0.963 |
| first crash TRUE | 0.126 / 0.163 / 0.195 | 0.954 / 0.965 / 0.939 |
| trigger in v1 rectangle / a v1 ray on it | 0.03–0.06 / — | 0.86–0.87 / 0.77–0.79 |
| trigger in v2 rectangle / a v2 ray on it | 0.37–0.40 / — | 0.99–1.00 / 0.93–0.94 |
| lead before first crash, p10 | — | 2.7–2.9 s (0.60–0.67 m) |
| TRUE on straddle, ledge_up, terraces, snags, field_hard | — | 0.000 |
| stop − push at contact, per s, W −0.5 | +0.39 to +0.43 | +1.13 to +1.21 |
| cost: TRUE on moving / turn steps of the eval blocker tiles | 0.14–0.16 / 0 | 0.53–0.59 / 0.40–0.43 |

The latch adds 12–14 points on moving-hold crash body-steps; the yaw twin carries the turn holds (0 → 0.95–0.96).
Neither works alone (`probe_slack_ablate.json`).

### B2. Blocker promotion (same knob as B3)

- **Rule.** up = active ∧ ¬failed; down = failed. A crash no longer votes. Crashes are priced by the reward (B1,
  BLOCKER_W) and judged by gate e.
- **Why.** Demoting on any crash pinned the blocker columns at level ≈ 1 (chests 0.91, walls 1.29, d ≈ 0.11) while
  the eval row is d 0.6–1 (`CHARTER.md:263-265`).
- **Prediction (arithmetic, confirmed by C4).** On T*'s eval blocker rows the fall rates are 0.24 (chests) and 0.09
  (walls) (`promo_replay.json`), so the drift is about +0.52 / +0.82 (1 − 2F) against −0.96 / −0.69 today. Pilot
  blocker columns fail 0.24 in training, about the flat rate, so they should behave like the legacy columns: a
  loop-back mean near 5.5 and about half of all decisions at level ≥ 6 (`diag/curriculum.md` §4 level chain).

### B3. Crossing promotion: B3loc (probe C §1)

- **Rule.** CROSS and VOID kinds: up unchanged (active ∧ ratio > 0.7 ∧ ¬failed ∧ crossed). Down = failed ∧
  ¬crossed ∧ the root ended within 1.2 m of the hazard's inner radius. Every other episode holds. A low ratio
  alone no longer demotes.
- **Inputs.** r_haz per column from the kind and `tile_cross_r` (trench, straddle) or constants (probe C table:
  trench 2.33, ledges 1.7, straddle 2.43, snags 2.12, terraces 1.7, pits / rubble / ramps 2.0 m). L_REACH 1.2 m
  (spawn feet sit at 0.98–1.06 m).
- **Effect on eval rows.** Every real hazard fall still demotes: drift −1.00 on trench and ledge_down, −0.99 on
  pits, the same as today. Only falls away from the hazard hold: straddle −0.17 → −0.09.
- **Break-even fall rate F\*** (q 0.85, facing model), today → B3loc: trench 0.44 → 0.56, ledges 0.35 → 0.47,
  straddle 0.34 → 0.52, snags 0.32 → 0.46, terraces 0.27 → 0.34, pits 0.28 → 0.34, rubble / ramps 0.255 → 0.34.
  Flat fall rate 0.227.
- **Rejected.** Causal B3 (vote fraction 0.00 on trench / ledge_down: it freezes hopeless columns). B3_plan (it
  changes the command RNG stream, a gate-a risk). F19's ratio rule (fall-blind: +0.94 to +1.00 on rows where
  every episode falls).
- **No vote window** by default. A symmetric window does not move F\*; the asymmetric one is a leniency dial (Q2).

### B4. Bottom rung (probe C §2)

A piecewise ladder: a new value at d = 0, linear to today's value at d = 0.6, today's expression above that.

| Parameter | Today at d 0 | B4 at d 0 | B4 levels 0 / 1 / 2 / 5 |
|---|---|---|---|
| pits depth | 0.10 m | 0.03 m | 0.03 / 0.075 / 0.125 / 0.26 |
| pits cover target | 0.40 | 0.05 | 16 / 27 / 33 / 32 holes stamped |
| trench width / depth | 0.15 / 0.10 m | 0.05 / 0.03 m | depth 0.03 / 0.08 / 0.135 / 0.29 |
| straddle height | 0.15 m | 0.04 m | 0.04 / 0.12 / 0.205 / 0.445 |
| terraces riser; ledge_down / ledge_up; snags; rubble max | 0.05; 0.05; 0.03; 0.05 m | 0.02 m each | (probe C table) |
| **chests height (added here)** | 0.60 m | 0.85 m | linear to today's 0.96 m at d 0.6; ±0.05 jitter unchanged |

- **Why.** Today's level-0 trench is a plausible foot trap: a 0.16 m slot, 0.10 m deep, with vertical walls; about
  78 % of crossings put a pad fully in it, and 48 % of T*'s swings lift less than 0.10 m. Level-0 pits is the
  densest field on the ladder (80–86 holes stamped). B4's level 0 sits at T*'s p10 swing apex (3.9 cm) and inside
  the ±2.5 cm roughness.
- **Chest floor.** Training chests at d ≤ 0.25 (0.60–0.75 m) overlap eval straddle beams (0.48–0.70 m), so a
  "stop near tall things" habit could spread to straddle (PLAN deferred item 12; probe S §5). A 0.85 m floor keeps
  every training chest above the 0.70 m straddle cap. The eval band is unchanged.
- **Side effects.** Training level 5 (d 0.556) changes slightly. The U2 rows (d < 0.6) change geometry, so T*'s
  U2 rows run at the new code_sha. Existing ladder tests at d 0 and 0.5 (`tests/unit/test_site_terrain.py`) get
  new values.

### M1. Terrain levels into p3a / p3b (probe C §3)

- **Fact.** Each stage is a new process; checkpoints hold no env state; levels restart at U{0,1,2}
  (`terrain_importer.py:335-353`). p3a and p3b get about 52 decisions per env each.
- **Fix.** `KRABBY_MAX_INIT_TERRAIN_LEVEL=9` for p3a and p3b only, so they start at U{0..9} and re-sort in about 2
  episodes per level change. It goes in the spec's `payload.training` block, which `pipeline.py:228-231` adds to
  every `overlay_from` stage and to nothing else. No `pipeline.py` change.
- **Not built.** M2 (an exact per-column carry). It is needed only with a vote window or an EMA (Q2).

### Telemetry

- **Per kind, per iteration counts** (not means): episode ends, crossed, failed, applied up, applied down, held.
  This fixes the 1024-episode rings that never fill for single-column kinds and the stale `extras["log"]`
  re-counting (`diag/curriculum_verify.md` items 4 and 12).
- **Per hazard kind:** the mean over the kind's envs of its primary ladder parameter, in metres (pits depth, trench
  depth, straddle height, riser / drop / snag / rubble max), from each env's own level. T1 and T2 read it (F1).
- **Blocker columns:** blocked share; latched-only share; yaw-blocked share; blocked share on moving-command steps
  with a non-foot link near a blocker (the crash recorder's 2-px near mask) whose command points at the blocker
  (ĉ · (nearest blocker cell − root) > 0; T4); crash share given blocked; episode ends and crash episodes per
  (kind, level) (T3); cross-track deviation in the 2 s before an onset (the "steer into a blocker to park" watch).

### Monitors (campaign scripts; `thresholds_site_v1.json` untouched)

- **Stall rule** (probe C §4, replacing `stop1.stall_*` for later reads). Per kind, reads every 100 its after a
  500-it warm-up: level over the last 100 its < 2.0 ∧ slope over the last 500 its ≤ 5e-4 per it ∧ (applied up-share
  < 0.5, or vote rate < 0.3), holding at 3 consecutive reads. crossed − failed is a co-read. **Level clause in
  metres (P2-4).** For hazard kinds with a primary-metres tag, "level < 2.0" is read as "last-100 mean primary
  metres < that kind's old-ladder value at level 2.0": pits 0.165, trench 0.18, straddle 0.27, terraces 0.085,
  ledges 0.115, snags 0.07, rubble 0.095 m (probe C §2 table; frozen in `pilot2_lines.json`). B4 level 2 is
  shallower (trench 0.135 m), so a level clause would miss pilot-1's stuck geometry. Kinds without a metres tag
  (chests, walls, ramps) keep L < 2.0. The vote-rate clause is
  new here: under B3loc a policy that stops at a rim without falling holds forever and casts no vote (at the flat
  fall rate B3loc votes in 0.42–0.55 of episodes, probe C §1b). That clause is unreplayed. Pilot-1's tfevents
  carry no applied-vote counts (`curriculum_verify.md` item 12), so C6 checks the two forms separately (C6a / C6b).
  The step-8 early read acts on the rule as specified here, vote-share clause included, with the M-form
  (`stall_monitor.py:93`) as a co-read. Pilot-2 is the first real read of the vote-share clause; at STOP 1b it is
  a report.
- **Re-plan rule.** "All three below half" is retired. STOP 1b uses the lines below.
- **Lines file.** `pilot2_lines.json`, frozen by sha256 in the CHARTER before pilot-2 trains. `readout.py` gains
  `--stop1b` and `--lowband` (campaign script, outside code_sha).

### U2 lower-band rows (report-only)

- **Where.** A new manifest `manifests/scenarios_site_lowband.yaml`, generated by `make_site_manifest.py` (it
  gains an extra-rows key). `scenarios_site.yaml` stays byte-identical (`--check`).
- **Rows.** `site_trench_d00_03__omni`, `site_trench_d03_06__omni`, `site_ledge_down_d00_03__omni`,
  `site_ledge_down_d03_06__omni`. Field_hard's schedule, 80 s, 100 episodes, `KRABBY_SITE_DIFF` 0:0.3 / 0.3:0.6,
  `KRABBY_SITE_LADDER b4`. No `_flat` twins.
- **Runs.** T* es1–2 (in `SITE9_tstar`), pilot-2 es1, the new teacher es1–2 at step 9.
- **Read.** Completed ∧ crossed, completion, fall time, root r_max, paired against T* at the same code_sha.
  Report-only; no gate line.

## CPU acceptance (binding: a FAIL means no GPU)

| # | Check | Pass line | Source of the line |
|---|---|---|---|
| C1 | unit tests: `test_site_task_math`, `test_site_rewards`, `test_site_curriculum`, `test_site_terrain`, knob tests; TP tests (87); campaign tool tests (50) | all pass. New: corridor / latch / yaw truth tables; the `loc` truth table with its hold rows; B2; yaw twins bitwise on unblocked rows; yaw-blocked turn hold: excess-feet and foot-idle twins 0 for a six-foot stand, facing twin 0.2; telemetry counts equal episode ends under a stale-dict replay; M1 unset gives 2; critic group: actor width 1149 / 1924 unchanged, critic + 4, strict save → load and eval-runner load | PLAN Verification; `CHARTER.md:181,287`; probe K §1, §4 |
| C2 | default-off neutrality: config dump with every new knob blank vs the pre-move dump for `envs/pilot.train.env`, every chain stage and T*'s eval env; `step6_envs.py check`; `chain/spec_audit.py`; `chain/offline_checks.sh` | bit-identical (no `critic` group); 0 failing | PLAN Verification |
| C3 | slack replay through the product function (`results/replan/scripts/probe_slack.py`, `probe_graded.py`, `probe_stand.py`) on the 3 blocker rows and the 9 false-positive rows | crash body-steps TRUE ≥ 0.95 per row; first crash ≥ 0.93; v1 rectangle ≥ 0.85; v2 ≥ 0.98; false positives exactly 0.000; stop − push ≥ +1.0 per s at −0.5; quiet stand − march ≥ +0.15 per s on moving, turn and move_turn holds (probe K: +0.17 to +0.30); every GB number, rec-4 labels included, within ±0.005 of `probe_slack.json` / `probe_graded.json`. Also report the blocked share on near-blocker moving steps whose command points at the blocker, T4's denominator (sets T4 below; probe G: TRUE 0.996–0.998) | probe S §3–5; probes G, K |
| C4 | promotion replay through the product rule (`promo_replay.py`, `fstar_rules.py`) | `loc` drift ≤ −0.99 on trench, ledge_down and pits (T* and pilot); blocker drift > 0 on T*'s chests and walls rows; F\* ≥ 0.34 on every CROSS / VOID kind; within ±0.01 of probe C | probe C §1 |
| C5 | layer byte-equality through the product ladder (`stamp_levels.py --eq-only`), chests included | 2475 / 2475 equal at d ≥ 0.6; level-0 values equal the B4 table | probe C §2 |
| C6a | stall monitor, M-form (L < 2 ∧ crossed − failed < 0 ∧ slope ≤ 5e-4), through `readout.py` on pilot-1's tfevents | fires at it 700 on pits, trench, straddle, terraces, ledge_down, ledge_up, chests, walls; at 1000 on rubble; never on flat, field_sparse, field_dense, ramps. Run in both forms: levels, and the metres clause through the old-ladder conversion (identical by construction) | probe C §4 (`stall_monitor.py:93`) |
| C6b | stall monitor, vote-share clause (applied up-share < 0.5, or vote rate < 0.3) | a unit truth table, and a synthetic windowed-count stream in the new telemetry format whose fire / no-fire iterations are fixed in advance: exact match | — (no real data; first real read on pilot-2, report) |
| C7 | manifests | `make_site_manifest.py --check` byte-identical on `scenarios_site.yaml`; the lowband manifest validates | — |
| — | report, not binding (B5): crab_failure_flat over the first 3000 its of F19's own c6x → p2a stage (main checkout tfevents), the prior for the step-8 early-read fall line. The site-DR increment stays unknown | — | `CHARTER.md:246-247` |

A fix after T*'s new-code rows have run moves code_sha again and re-runs those rows (Budget, risk 6).

## Steps

**R0. The U5 review — DONE (2026-10-29, 0 GPU-h).** Verified; tested on CPU (probes G, K, F); decided in
"Literature". The judgement left is Q5.

**R1. Audit, then your decision.** Audit this revision (settled 4; cap 3 passes, all run). Then you approve or change it
and answer Q1–Q5.
→ opus · xhigh (auditor) — gate semantics and premises. ✓ fable · high — independent second audit.
→ you — the decision.

**R2. The code move** (0 GPU-h).
- Product code: B1–B4, M1, the critic group, telemetry, strip / carry keys, tests. One code_sha.
- Campaign scripts: readout modes (with the rec-4 labels), monitors, lowband manifest, `step6_envs.py` for pilot-2,
  queue scripts.
- CHARTER entries, before any number: the reversal of "Slack envelope"; the knobs; PLAN step 4's re-wording; the
  frozen `pilot2_lines.json` sha.
- Before that freeze (CPU, A2-4): T1's null replay. Run `fstar_rules.py` and the level chain under B3loc + B4 for
  2000 its at 12–13 envs per column, with a null (no skill gain) fall model pinned in `pilot2_lines.json` before it
  runs (P3-2; pilot-1's per-kind rings are whole-run means, so a fitted depth slope is not identifiable): the flat
  share (0.227) is a hazard-independent fall at a uniform time; the rest of each kind's fail rate is a localised
  rim fall that always votes down; fail versus depth is linear through the flat rate at B4 level 0 and pilot-1's
  pooled rate (trench 0.555, ledge_down 0.444) at its mean realised depth. Record the p95 of the last-100 mean primary metres for trench and ledge_down. Also record T3's
  expected band counts from the B2 chain (`fix2_checks.json`).
→ opus · high — the redesign the result rests on. ✓ fable · high — independent review of the diff against this
revision (default-off neutrality, swap sets, promotion truth table, ladder knee).

**R3. CPU acceptance C1–C7** (0 GPU-h). Binding. A FAIL goes back to R2.
→ sonnet · medium — runs pre-written scripts against fixed lines; a fix escalates to opus · high.

**R3b. PF2: the step-8 preflight at the new code_sha** (≈ 0.62 GPU-h; P2-3). It runs with the new knobs and M1 = 9,
on the step-8 spec edited as in "Step 8 changes", with the site length from Q1. Its resumes and `gate_row.sh` loads
check the critic group; a load failure unarms it (blank knob, no code move). It runs before T*'s rows and
pilot-2, so a PF2-forced product fix moves code_sha before any row is spent (back to R2–R3). code_sha is then
fixed for R4–R10.
→ main for GPU · sonnet · medium for the spec edit (`spec_audit.py` checks it).

**R4. GPU 1: neutrality and T*'s rows for STOP 1b** (≈ 0.45–0.65 GPU-h; part of `SITE9_tstar`).
- **Neutrality first.** T* field_hard es1 at the new code_sha (`gate_row.sh`, `p3b.field_hard.env`) must be
  bitwise equal to the saved row (digest `367b1f4e…`, `CHARTER.md:96-97`). T* trench es1 `--banks` at the new code
  vs its `SITE6_tstar` row: the two-tier rule of `rec_pair_cmp.py`. If either fails, apply the step-6 class rule;
  HALT if no class matches.
- **Then** T* es1 with T*'s step-6 launcher and recorder args: blockers `--banks`, ledge_down `--banks`, the four U2
  rows, straddle, ledge_up.
→ main — detached queue, one Isaac process.

**R5. Pilot-2** (≈ 1.6–1.9 GPU-h).
- An exact replica of step 7: T* `model_25992`, seed 19, 2000 its, 256 envs, obs v1, F19 DR, payload 0–180 kg,
  default site mix, the same doses.
- Declared changes only: the new code_sha, and three keys added to `envs/pilot.train.env`
  (`KRABBY_SITE_SLACK_GEOM=corridor`, `KRABBY_SITE_PROMOTE_RULE=loc`, `KRABBY_SITE_LADDER=b4`). `step6_envs.py
  check` proves exactly those three.
- Name `SITE7b_pilot2`. Rows: the same ten rows as R4, es1, with the same launcher and recorder args.
→ main.

**R6. STOP 1b read** (CPU; decide, record, notify). `readout.py --stop1b` against `pilot2_lines.json`, then the
decision table below. Then re-price steps 8–9 and seed B from the measured costs. If the projection exceeds 60
GPU-h: stop and ask, naming the trims.
→ opus · high — the read that commits most of the cap.

**R7. Before step 8** (0 GPU-h; PF2 ran at R3b).
- **M1 re-sort estimate (CPU, F3), before the re-lock.** A Markov re-sort from U{0..9}. Inputs: a per-kind
  fall-rate-by-level table (T*'s site rows at d 0.6–1, `promo_replay.json`; pilot-1 and pilot-2 tfevents at low
  levels) and the p3a mix. Output: the rolling-200 crab_failure and the episode-length ratio against the source
  stage's tail over p3a / p3b its 300–500. If either comes within 0.2 of its LIVE line (crab_failure 0.6;
  ratio 0.5), lower M1's cap or give p3a / p3b a later collapse `after` in the spec. The margin is 0.2, not 0.1,
  because there is no in-chain remedy for a transient (Step 8 changes). Either change is declared in the spec
  delta. It is a spec value, not code, so PF2 is not re-run.
- **Spec:** `chain/pipeline_site.yaml` as edited at R3b plus any M1 delta, `spec_audit.py` delta, re-lock.
→ sonnet · medium for the spec edit (`spec_audit.py` checks it) · opus · medium for the M1 estimate (a model with
a line attached).

**R8. Step 8, seed A** (PLAN step 8 with the changes below). → main.

**R9. Step 9 gate read** (PLAN step 9 unchanged) plus the U2 rows for the new teacher, es1–2, report-only.
- **First, the `SITE9_tstar` remainder** (≈ 3.0–3.4 GPU-h; F4): every other T* row step 9 needs, plus the U2 rows
  at es2. It runs only after seed A's p3b head passes its paired 0-kg precondition (`CHARTER.md:242-245`), right
  before the step-9 rows. Pairing is unchanged because code_sha is locked through the chain. A HALT before step 9
  spends none of it.
→ main for GPU · opus · high — the verdict.

**R10. Seed B** (PLAN step 8 seed B unchanged; its site stage is as long as seed A's). → main.

**R11. Close** (PLAN step 10). → sonnet · medium.

## STOP 1b: pilot-2 lines (frozen before pilot-2 trains)

Training telemetry is read from pilot-2's own tfevents, windowed counts, at the end of the 2000 its. Rows are es1,
paired with T* at the new code_sha.

| Line | Statistic | Line | Half (band edge) | Pilot-1 value |
|---|---|---|---|---|
| T1 hazard geometry climbing (in metres, not B4 levels: F1) | last-100 mean primary metres: trench depth and ledge_down drop each ≥ the larger of 0.198 / 0.148 m and the p95 of the null replay (R2, A2-4). 0.198 / 0.148 m is pilot-1's realised maximum (0.146 / 0.109 m) plus one B4 level (0.052 / 0.039 m), about B4 level 3.2 / 3.3. No slope branch: on pilot-1 the 1000-it slope was ≥ 5e-4 in 26 % of ledge_down windows (max 7.6e-4), 43 % on snags, 63 % on ramps (`scripts/fix1_slope.py`); these figures are recorded in `pilot2_lines.json` | both kinds | — (one kind = stop and ask) | old ladder: trench 0.146 m at it 0 → 0.105 m (levels 1.17 → 0.14); ledge_down 0.099 → peak 0.109 → 0.090 m (1.46 / 1.77 / 1.20) (`diag/primary.md:68-69`). Auditor's null estimate under B3loc + B4: ledge_down ≈ 0.10 m, trench ≈ 0.10 m (replayed at R2) |
| M curriculum mechanism (A2-4; it names a T1 miss, it is not a gate) | trench and ledge_down, each: last-100 mean B4 level ≥ 1.0 (above the floor), and up / (up + down) votes over the last 300 its in 0.3–0.7 (≈ 30 votes per kind: 60–70 ends × vote rate 0.42–0.55; SE ≈ 0.09) | both kinds | — | old ladder: trench level 1.17 → 0.14, ledge_down 1.20 at the end, falling (`diag/primary.md:68-69`) |
| T2 margin | crossed − failed > 0 over the last 300 its, on hazard kinds other than ramps. A kind also counts if its last-100 mean primary metres exceed pilot-1's realised maximum on that kind by ≥ one B4 level (per-kind values frozen in `pilot2_lines.json`) | ≥ 2 kinds | 1 kind | 0 kinds (ramps +0.05 only; probe C §4) |
| T3 blocker crash falling (level-matched: F2, B1; bands: A2-1, P2-2) | chests + walls crash-episode fraction per (kind, level band) bin, bands 0–2 / 3–5 / 6–9, its 1250–2000 minus its 500–1250. Only bins with ≥ 20 episode ends in both windows count, weighted by the earlier window's counts. If no bin qualifies, T3 reads **UNREADABLE** (report only; never below half). SE_diff is computed from the same qualifying bins (≈ 0.04–0.05 at crash ≈ 0.5 and the expected counts; P3-2) and recorded beside T3. The unbinned fraction is a report | ≤ −0.05 (recorded with its SE_diff) | ≤ +max(0.05, 2 · SE_diff) (not rising); above it reads **rising** | unbinned rose: chests 0.35 → 0.55, walls 0.39 → 0.47, at constant level ≈ 1 (`diag/blockers.md` §3d). Expected band ends per window under B2 (12–13 envs, F 0.09–0.45): 18–77 / 41–81 / 47–108; ≥ 1 band qualifies in 400 / 400 runs; a stuck column qualifies in band 0–2 only (`fix2_checks.json`) |
| T4 slack engages at contact range | blocked share on moving-command steps with a non-foot link near a blocker, where the command points at the blocker (ĉ · (nearest blocker cell − root) > 0). Receding commands and walls fully beside the chassis are not blocked by design (`probe_slack.md:88-89`) | ≥ 0.80 (or C3's value − 0.10 if C3 reads < 0.90) | — (a hard line) | no tag; today's predicate 0.06–0.08 on crash body-steps |
| R1 field_hard | completion, pilot-2 − T* | ≥ −0.10 | — (a hard line) | +0.065 (0.935 vs 0.87) |
| R2 blocker row | live crash-episode rate, pilot-2 − T* | ≤ −0.10 | ≤ −0.05 | +0.011 (0.916 vs 0.905) |
| V v1 visibility for R2 (one-sided: A2-1, P2-1; on pilot-2's failures: P3-1) | on pilot-2's es1 blocker row: share of its crash episodes (first crash, GB TRUE there) whose GB trigger, at the onset of the TRUE run containing that crash, lay inside v1's rectangle. It counts only approaches the policy failed to stop on, so a stopper's trigger held 1.2–1.9 m out does not enter. (Not read on T*: its rollout is unchanged by the move, so V would equal C3's v1 share and could never fire) | < 0.80 excuses a below-half R2; it never voids a passing one | — | not computed per crash; blocked-step share 0.86–0.87 on obedient policies (probe S) |
| R4 over-refusal (A2-3) | share of moving holds (all episodes with a hold ratio; move_turn excluded) whose vx tracking ratio < 0.10 (a stop), on straddle and on ledge_up, pilot-2 − T* | ≤ +0.10 on each | — (a hard line) | not run. T* es1 / es2: straddle 0.244 / 0.250, ledge_up 0.169 / 0.172 (SE ≈ 0.02); a full refusal of every hold below 0.5 reads 0.51 / 0.51 and 0.69 / 0.67, i.e. +0.26 / +0.50 (`fix2_checks.json`). The median ratio moved only −0.10 under that refusal (`audit2_r4_ratio.json`) |
| report | primaries at d 0.6–1; the four U2 rows; R2 split by hold (moving vs turn); latched-only share; cross-track deviation; stall monitor; rec 4 (OA §8): FS / FU, refuse / fail / pass per onset, crash at 50 / 100 / 250 / 500 N (horizontal force); six-feet-down share and touchdowns per s on blocked steps | — | — | T\*: FU within 2 s 0.88–0.92, FS 0.018–0.044 (probe G); stand hold six-down 0.011–0.013, 4.9 touchdowns per s (probe K). FU counts a stopping policy's own stops |

R2 is binding unless it reads below half while V < 0.80. Then R2 is reported split by hold, and T3 carries the
blocker read.

**Decision table.** Rows are read top to bottom and any matching stop-and-ask or HALT row acts; the continue rows
apply only when no stop-and-ask row matches (C1–C7 and neutrality, T4, R1, R4 and the T1 rows take precedence over
"R2 met"; P3-1 fable).

| Outcome | Reading | Action |
|---|---|---|
| C1–C7 or the R4 neutrality fails | implementation defect or a leak | no further GPU; fix on CPU; HALT if the class rule fails |
| T4 fails | the predicate does not engage on pointing-at-blocker training steps | CPU replay of the product predicate on pilot-2's es1 blocker row against the training tag's definition. A mismatch is a defect: HALT, fix on CPU (risk 6). No mismatch: stop and ask |
| R1 fails | regression on field_hard | stop and ask |
| R4 fails on either row | the stop habit spreads to straddle or ledge_up | stop and ask |
| T1 fails on a kind, M met on it | the column finds its frontier but shows no skill gain under v1 in 2000 its. The v1 warm start is a pessimistic proxy for the v2 chain (`SYNTHESIS.md:150`), so this is no gate-b forecast | stop and ask |
| T1 fails on a kind, M missed on it | the curriculum mechanism does not work on that kind (it sinks or stalls) | stop and ask |
| T1 met, T2 at 0 kinds | the primaries climb in metres; crossed − failed is not a progress test under B3loc (probe C §4 caveat 2) | continue, recorded |
| R2 met (whatever T3 and V read) | the eval row gate e reads improved | continue on the blocker axis, recorded (T3 rising is recorded) |
| R2 below half and V ≥ 0.80 | stopping is not learned | stop and ask (gate e expected to fail); the remedy is Q5 |
| R2 below half and V < 0.80 (R2 excused) | T3 decides: rising or UNREADABLE → stop and ask; not rising → continue, recorded | as read |
| R2 in the band and T3 rising | weak blocker learning | stop and ask |
| R2 in the band and T3 UNREADABLE | no level-matched evidence | the band default (continue, recorded) |
| every line met | the design works under v1 | continue to R7 |
| anything else in the band, nothing below half | partial effect | **continue (default fixed now)**, recorded |
| any line below half not listed above | not foreseen | stop and ask |

A stop-and-ask here comes at about 9.6–10.0 GPU-h spent (6.9 + R3b + R4 + R5).

## Step 8 changes

- **Spec** `chain/pipeline_site.yaml`:
  - site stage (`p2a`) overlay adds `KRABBY_SITE_SLACK_GEOM: corridor`, `KRABBY_SITE_PROMOTE_RULE: loc`,
    `KRABBY_SITE_LADDER: b4`;
  - `payload.training` adds `KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'` (reaches p3a and p3b only, `pipeline.py:228-231`);
  - every stage from s1 adds `KRABBY_SITE_CRITIC_OBS: '1'` (one critic width for every resume; probe K §4);
  - `row_strip` adds the four training-only keys;
  - site stage `iters` is 8000 with no `site_extension` block (Q1 a), or 11000 as now (Q1 b);
  - edited at R3b (before PF2); re-lock at the new code_sha at R7.
- **Early site-stage read.** At site iteration 3000 (and 6000), CPU on tfevents. It reads the stall monitor (the
  specified form, M-form as co-read; see Monitors), T1, M, T3 (level bands, as at STOP 1b), T4
  (pointing-at-blocker denominator) and the hold shares, then records and notifies. The stage keeps running. One
  pre-registered line (B5) makes it a stop-and-ask: crab_failure_flat over the last 300 its ≥ 0.34 (the lowest
  B3loc F\*). That breaks the margin B3loc and B4 rest on, since the site stage runs a fresh c6x walker under site
  DR with no payload, which pilot-2 does not measure. A per-kind total fail rate is not compared with F\* (P2-5):
  F\* is a break-even for hazard-independent falls, and a column at its frontier fails about 0.4 in total. The
  prior is the C-table report row (F19's own c6x → p2a). The stage keeps running while you decide.
- **The early read is record and ask only (A2-2).** `pipeline.py` has no in-chain resume with a changed overlay.
  `continue --amend` re-gates the recorded head (`pipeline.py:3066-3079`, 1967-1970). A manual stop leaves a head
  off the planned iteration, which raises a DRIVER HALT (1984-1988). A spec re-lock mid-chain GUARD-halts
  (1799-1805; `CHARTER.md:225-226`). So acting on a read means killing seed A's site stage and losing it. At the
  3000 read that is about 1.8 GPU-h (3000 × 2.148 s, pilot rate; the v2 + site-DR rate was not checked). Any
  re-run is a new chain under a re-locked spec, a re-plan for you to decide. Whether it can start from the c6x
  head rather than from s1 was not checked. The rest of R8 is saved.
- **Unchanged:** stage gates (F19 v1.2), the 0-kg judge, the step-9 fill and identities (`CHARTER.md:242-245`).
  The LIVE collapse line is also unchanged, except that p3a / p3b's `after` may move if R7's M1 estimate requires
  it.

| Step-8 event | Action |
|---|---|
| early read: the stall monitor fires on trench or ledge_down, or T4 < its line | record, notify; the stage continues; you may kill (the stage is lost, above) |
| early read: the fall line above | record, notify, stop and ask; the stage continues until you answer (a kill loses it) |
| site head misses field_hard ≥ 0.635 | Q1 a: the site gate's FAIL → HALT. Q1 b: as the CHARTER pre-pin entry (judged on the 11000 head) |
| LIVE collapse in p3a / p3b early (a possible M1 transient) | the existing LIVE kill, then stop and ask. There is no in-chain lower-cap remedy: `--accept-chance` resumes the window under the pinned overlay (`pipeline.py:3044-3060`), which redraws U{0..9} and repeats the transient (`pipeline.py:228-231`); `--amend` only re-gates the collapsed head; a spec edit GUARD-halts. The options are accept-chance or abort. R7's 0.2 margin is the only protection |

## Budget (GPU-h; cap 60, U4)

Row cost 0.045–0.065 GPU-h: step 7 ran 12 rows plus probes in 0.53 h (`LOG.md:31-32`); step 6 stage B ran 20 rows
in 1.25 h (`LOG.md:14`).

| Item | Without the extension | With it | Source |
|---|---|---|---|
| Spent (step 6 3.4, step 7 1.8, preflight try 1 ≈ 1.05, try 2 ≈ 0.62) | 6.9 | 6.9 | `CHARTER.md:326` |
| R4 T* rows for STOP 1b (10 rows; part of `SITE9_tstar`) | 0.45–0.65 | same | row cost |
| R5 pilot-2: training + 10 rows | 1.64–1.88 | same | 2000 × 2.148 s (`LOG.md:31`) + rows |
| R3b PF2 | 0.62 | same | `CHARTER.md:321-326` |
| R8 seed A chain + stage rows | 22.7–23.4 | 24.8–25.5 | `CHARTER.md:252-254`; extension 2.06 |
| R9 `SITE9_tstar` remainder (incl. U2 es2), after p3b's 0-kg PASS | 3.0–3.4 | same | step-6 cost 3.4 (not itemised) |
| R9 step 9 + U2 rows of the new teacher (8) | 8.4–10.5 | same | PLAN Budget 8–10 + rows |
| R10 seed B | ≈ 11.6 | 13.4 | `CHARTER.md:252-254`; 3000 × 2.211 s = 1.84 h (arithmetic, not checked) |
| **Total** | **55.3–59.0** | **59.2–62.9** | |

R0 adds no GPU cost (4 critic inputs; the rest is CPU).

**Trims (the PLAN-named ones, priced).**

| Trim | Saves | Note |
|---|---|---|
| the +3000 extension, seeds A and B | ≈ 3.9 | settled 10: Q1 |
| site-DR report rows (6) | 0.27–0.39 | report-only |
| es3–4 confirmation rows (16: new teacher and T*, primaries and twins) | 0.72–1.04 | dropping them **overrules the frozen `confirm` gate** |

With the extension, even both other trims leave the top at about 61.4. No remedy iteration fits (≈ 12–15 GPU-h,
PLAN Budget). Reaching the cap means stop, record, ask (settled 5).

## Not checked

- How a policy that actually stops behaves (every replay, probes G, K, F included, is of T* or pilot-1); whether a
  marching knee touches the blocker.
- The predicate on training commands (10-s random segments, up to 0.35 m/s); only the eval schedule was replayed.
- Feet-edge, stumble and orientation terms in the static payoff (probe K models the other active terms).
- Why GB misses ≈ 4 % of crash body-steps and 3–5 first crashes per row (payoff there ≈ 0 at −0.5, probe F).
- Policy reaction lag; a stop from 0.25 m/s on every heading at 0 / 180 kg (rec 10).
- The critic group in the student loader; the student camera's range against the latch radius.
- Any simulated fall rate on B4 tiles. "About the flat rate at level 0" is a prediction.
- Physical foot trapping in today's level-0 trench (geometry and gait arithmetic only).
- Gait statistics under payload 0–180 kg or site DR (the footfall numbers are 0-kg eval rows).
- L_REACH 1.2 m is untuned. B3loc's break-even for hazard-caused falls was not computed.
- B2 on training episodes (only eval-row arithmetic, confirmed in C4 on eval rows).
- Whether `spec_audit.py` and the lock accept a new key in `payload.training`, or a key in every stage (the critic
  group).
- The step-8 site stage's baseline fall rate (no payload, site DR, v2). The early-read fall line watches it; F19's
  c6x → p2a prior is read on CPU at R3.
- T1's null equilibrium under B3loc + B4 (the auditor's arithmetic estimate, ≈ 0.10 m on both primaries). It is
  replayed at R2, before the lines freeze; not yet run.
- T3's band counts on real B2 telemetry (only the auditors' column model, `fix2_checks.json`). R4's < 0.10 share on
  a policy that stops (only T*'s rows and a counterfactual).
- The reset-frame deaths on blocker rows (es1 5, es2 9 envs).
- The constant history latent under v1 (`diag/primary.md` §e); its v2 behaviour.
- Seed B's share of the extension (1.84 h is arithmetic).

## Risks

1. **Over-refusal.** GB is TRUE on 0.53–0.59 of moving steps on dense eval blocker tiles. That is what gate e asks
   for (U3), but the habit may spread to tall non-blockers (straddle beams; not checked). Guards: the chest floor,
   R4, gate b's co-gate; rec 4 measures it. The lever is a shorter lead or GA (w 1.2: −4 to −6 pp), not the latch
   (probe G).
2. **Latch exploit.** A policy could park next to a blocker for income, or steer one into the corridor. The
   corridor follows the command and drift costs tracking, so the gain is bounded. Cross-track telemetry watches it.
3. **v1 is pessimistic.** 13–14 % of blocked steps have no trigger in v1's rectangle and 21–23 % no v1 ray on one.
   V and the split by hold keep a v1 blind spot from firing a false stop.
4. **Refusal at a rim holds forever** under B3loc. The vote-rate clause of the stall rule (unreplayed) watches it.
5. **M1 transient.** p3a / p3b start some envs above their competence. Falls there demote fast, but the LIVE
   collapse line could fire early. R7's CPU re-sort estimate checks the margin before the re-lock. A
   `--accept-chance` resume would repeat the transient.
6. **No room for a second code move.** Another move re-runs T*'s rows (≈ 3.9) and likely pilot-2 (≈ 1.9). That
   breaks the cap: stop and ask. A constraint formulation is such a move (Q5).
7. **Nothing yet shows 0.33–0.45 m trench crossing is learnable.** The U2 rows give a curve if gates b / c read 0.

## Questions only you can answer

1. **Settled 10, the +3000 extension.** (a) Drop it for seeds A and B; a field_hard miss at the 8000-iteration site
   head is a HALT. Projected 55.3–59.0 GPU-h. Recommended. (b) Keep the unconditional 11000 iterations. Projected
   59.2–62.9 GPU-h: the top end crosses the cap, and the only trim large enough to matter (es3–4 confirmation rows)
   would overrule the frozen `confirm` gate.
2. **Promotion leniency.** No vote window (recommended), or the asymmetric window (up 2-of-4 / down 3-of-4: F\*
   +0.10–0.11; needs the exact carry-over M2 and more code). The review's EMA (OA §10 [71]) is the same dial.
3. **Frozen gates.** This revision overrules none. Any trim of the es3–4 confirmation rows, or any change to gate
   e's row or line, would be an overrule and needs your explicit yes.
4. **Site DR in pilot-2 (B5).** (a) Keep pilot-2 an exact replica of step 7, with no site DR (recommended). This
   keeps the clean A/B against pilot-1, and the step-8 early-read fall line catches a site-DR rise in the fall rate.
   (b) Add site DR (no payload) to pilot-2's training env. STOP 1b would then measure the fall-rate margin under
   site DR. Its paired rows are unaffected, because the DR keys are stripped from eval (`site_keys.py`
   EVAL_STRIP_KEYS). It costs the clean A/B against pilot-1.
5. **The remedy if pilot-2 does not learn to stop** (R2 below half, V ≥ 0.80; rec 5). A pre-approval acts only on
   that row, never on R2 below half alone. The literature's is a cost
   critic (N-P3O) or blocker-scoped CaT with rewards clipped ≥ 0 (OA §6 [45, 46, 50]): a second code move (PF2,
   R4's rows, a pilot-3: ≈ +2.7–3.2 GPU-h, projected 58.0–62.2; risk 6). (a) Keep the stop-and-ask; a constraint
   remedy then comes with a cap decision (recommended). (b) Pre-approve a pilot-3 at BLOCKER_W −1.0, same code_sha
   (+1.64–1.88, projected 56.9–60.9); it adds margin only on GB-missed steps (probe F), and OA §2 predicts a bigger
   weight keeps the compromise. (c) Pre-approve the constraint move and a cap of about 63 GPU-h; this **reopens U4 / settled 5 (cap 60)**. A shield cannot
   pass gate e, which judges the teacher alone.
