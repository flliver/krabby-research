# Critique of the STOP 1b decision memo (`MEMO.md`), 2026-10-29

Independent read, CPU only (`CUDA_VISIBLE_DEVICES=""`), no Kit, no git writes. Nothing outside this directory and
the session scratchpad was written; no product code, PLAN, CHARTER, thresholds or lines file was touched. Every
number below is from a file named beside it or from the two scratch scripts, whose outputs are copied here as
`MEMO_CRITIQUE_rederive.json` and `MEMO_CRITIQUE_f19_p2a.json` (scripts: scratchpad `critique_rederive.py`,
`critique_f19_p2a.py`; run with `PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour`, the campaign's `readout.py`
imported by path).

## Verdict

**Supports, with caveats.** The memo's numbers match their sources (every one I re-derived does). Its option (d) is a
defensible budget decision under the 60 GPU-h cap, and its reasons for not running a v1 pilot-3 hold. What does not
hold at the confidence the memo gives it is the sentence the recommendation rests on, "the teacher is unlikely to
learn stopping": it is drawn from one pilot, not two; two of its three diagnosed causes are shared with a stage of
this lineage that did learn a scan-conditional behaviour; and the memo applies to the blocker question the very
proxy it rejects for the skill question. The memo also under-reads two risks to (d) itself: the gate-e "no worse
than T\*" falls line, which pilot-2 passes at es1 only through its standard error, and the shallow-trench
regression, whose cause is untested while two of its three candidate causes (B4, loc) are in the locked step-8 spec.

## 1. Numbers re-derived

| memo number | re-derived | source |
|---|---|---|
| R2 blocker crash-episode rate 0.926 vs 0.905 (+0.021) | 0.9263 vs 0.9053, diff +0.0211, n 95 (5 step-0 deaths {13, 22, 27, 28, 78} dropped), BELOW_HALF | `readout.r2_read` on the es1 rows (`MEMO_CRITIQUE_rederive.json` → `r2`) |
| blocker-row fall rate 0.158 / 0.147 / 0.242 | T\* 0.1579, pilot-2 0.2421 (same script); pilot-1 0.1474 | `results/stop1/stop1_read.json` → `blocker_crash_es1/pilot/fall_rate` |
| T1 metres 0.0751 / 0.0631 m | last-100 mean `site_metres/trench` 0.075109, `ledge_down` 0.063074 | pilot-2 tfevents (`tf:pilot2`) |
| crash given blocked, chests run → last 500: 0.25 → 0.27; walls 0.31 → 0.27 | chests 0.2520 → 0.2672 (quarters 0.251 / 0.250 / 0.237 / 0.267); walls 0.3092 → 0.2748 (0.335 / 0.347 / 0.280 / 0.275) | counts `site_blk_blocked_crash` / `site_blk_blocked`, pilot-2 tfevents |
| trench d 0–0.3: 0.62 (38 falls) vs 0.82 (18); 21 : 1 discordant, p 1.1e-5 | completion 0.62 vs 0.82; falls 38 vs 18; pilot-2-only 21, T\*-only 1, both 17; exact McNemar 1.10e-5 | `readout.falls_of` / `eps` on the lowband rows |
| ledge_down d 0–0.3 / 0.3–0.6: 0.93 / 0.19 vs 0.97 / 0.27 | 0.93 vs 0.97 (6 : 2, p 0.29); 0.19 vs 0.27 (16 : 8, p 0.15) | same |
| lr_applied 1.92e-5, KL 0.0124, clip share 1.0 | whole-run means 1.921e-5, 0.01242, 1.000; grad_norm 12.0, clip_frac 0.178, std 0.802 → 0.812 | pilot-2 tfevents |
| field_hard 0.88 / 0.95 / 0.92 | these are es1 values (pilot-1 pooled es1–2 is 0.935 vs 0.87); consistent | `stop1_read.json` → `field_hard/per_es/es1`; `stop1b_read.json` → `r1` |
| null meets T1 in 0 of 4000 replicas; p95 0.103 / 0.096 | `replicas_per_column_size` 4000; `null_p95_m` trench 0.102513, ledge_down 0.096063 | `results/replan/t1_null_replay.json` |
| budget: remaining 45.7–48.9, total 57.6–60.8; (a) 60.3–64.0; (b) 59.2–62.7; step-9 HALT 46.0–49.2; kill at site it 3000 ≈ 11 GPU-h, saves 23–26 | arithmetic on PLAN_rev1 Budget rows + 11.9 spent: all reproduce (18000 × 2.211 s = 11.05 h; (22.7–23.4) + (3.0–3.4) + (8.4–10.5) − 11.05 = 23.0–26.2). See issue 4 for what the 11 omits | PLAN_rev1 Budget; `chain/pipeline_site.yaml:22` (s1 6000 → c4 1500 → c5 1500 → c6 2000 → c6x 4000 → site 8000) |

One new number the memo marked "not checked": **gate e as frozen, run on pilot-2 es1** (`readout.gate_e`, names
`new` = SITE7b_pilot2 / `tstar` = SITE9_tstar, ess (1,)): crash +0.0211, SE 0.0209; falls +0.0842, SE 0.0573;
conditions "crash ≤ T\* + max(0.04, 2·SE)" PASS, "falls ≤ T\* + max(0.05, 2·SE)" PASS, "crash ≤ 0.10" FAIL
(`MEMO_CRITIQUE_rederive.json` → `gate_e_pilot2_es1`).

## 2. Issues, most severe first

### 2.1 "Two pilots had a verified, early incentive" — pilot-1 did not (recommendation §4, first bullet)

Pilot-1's slack was the thing STOP 1 diagnosed as unobservable: blocked on 6–8 % of crash body-steps, its trigger
inside the v1 scan on 3–6 % of blocked steps, off at contact, no latch, no yaw twin (`results/stop1/diag/SYNTHESIS.md`
§2.1 "why training did not fix it"; PLAN_rev1 Context). Only pilot-2 had the verified early incentive (GB TRUE
0.952 of crash body-steps, lead p10 2.9 s, `blockers2.md` §2). The evidence that "a verified incentive produces no
response" is therefore n = 1, one seed, 2000 warm-start iterations. The memo's own confidence label ("medium-high")
is already generous for one pilot; the sentence that doubles the sample is wrong as written.

### 2.2 The memo rejects the v1 warm-start pilot as a proxy for skill, then uses it as decisive for stopping

The memo (and PLAN_rev1, `SYNTHESIS.md:150`) calls the v1 warm start "a pessimistic proxy for the v2 chain" and on
that basis says "only a v2 run can answer the skill questions". The same proxy is then treated as settling the
blocker question ("the teacher is unlikely to learn stopping"; option (c) "gate e fails", stated without a
confidence). The three causes the memo names are either warm-start / v1-specific or shared with a stage that did
learn:

- **Pinned LR and every-minibatch clipping are this lineage's normal regime, including where scan-conditional
  avoidance was learned.** F19's own c6x → p2a field stage, seed 19 (`logs/rsl_rl/crab_hex_omni_teacher/2026-10-21_23-06-12_seed19_X06_p2a_A15pB`,
  main checkout; 5000 its) ran at lr_applied 1.82e-5, `Loss/learning_rate` 1.22e-5, KL 0.0122, grad_clip_share
  1.000, grad_norm 13.0, clip_frac 0.173, std 0.80 (`MEMO_CRITIQUE_rederive.json` → `tf:f19_p2a_X06`): the same
  numbers as pilot-2 to two digits. In that regime the stage learned: crab_failure 0.284 → 0.222 → 0.195 over its
  first three 500-it windows (0.202 in the last), `Train/mean_reward` 53.5 → 62.2 → 63.2 → 64.1, `terrain_levels` 4.1
  → 6.3 (`MEMO_CRITIQUE_f19_p2a.json`). F19's p3b stage (T\*'s own last stage) shows the same optimiser numbers
  (lr 1.86e-5, KL 0.0124, clip share 1.0). So "LR near its floor + clip share 1.0 + diffusive weights" cannot by
  itself be the cause: it is the background against which every F19 stage trained. What is pilot-specific is the
  3.5 % blocked-sample share and the v1 scan under-use; the memo folds all three together as cause 1.
- **The under-used scan is a v1 property.** The scan encoder's effective input is ≈ 71 % leaked prop-tail columns
  under v1 (`stop1/diag/primary.md` §e via `SYNTHESIS.md` §2.3); v2 fixes the slicing and halves the ray pitch, and
  the step-8 chain arms the critic group (rec 7), which pilot-2 could not. The memo lists "conditioning on an
  under-used input" as the mechanism that makes cause 1 bind; that mechanism is weaker or absent in step 8.
- **A from-scratch site stage is not a 2000-it warm start.** The step-8 site stage resumes c6x (a ring / field
  walker, `chain/pipeline_site.yaml:22`) for 8000 its. Whether a walker that has not yet converged on the site mix
  learns a 3.5 %-share exception is not what pilot-2 measured.

None of this says the teacher will learn to stop. It says the memo's forecast for (c) deserves the same
"low-medium" it gives (a), and that the U3 overrule it recommends is being argued from a proxy the memo itself
disqualifies two paragraphs earlier. The honest framing is: (d) is a budget choice (no cap for a second code move),
not a result.

### 2.3 Option (d)'s "no worse than T\*" lines are live, not a formality

The memo writes "pilot-2 reads +0.021 crash, +0.084 falls (2·SE not checked)". Checked (§1): at es1 the falls line
passes only because 2·SE = 0.115 exceeds the +0.084 rise; the 0.05 floor alone would fail it. Gate e is read on es1–2
pooled (`readout.gate_e` default `ess=(1, 2)`, n ≈ 190); if es2 repeats es1 the SE halves to ≈ 0.040 and
2·SE ≈ 0.081 < 0.084, a FAIL. The blocker-row fall rate has moved 0.158 (T\*) → 0.147 (pilot-1) → 0.242 (pilot-2),
and the memo's own §1 table shows it without comment. Under (d) seed A can still HALT at gate e on the falls line
even with the 10 % absolute line dropped; the memo's "gate b binds" for (d) is incomplete. Not measured: es2 of the
pilot-2 blocker row (≈ 0.05 GPU-h) would settle whether the +0.084 is real.

### 2.4 The pre-registered 3000-iteration stop line is uncalibrated for the step-8 walker, and its cost is understated

- **Calibration.** The null p95 (0.1025 / 0.0961 m) is the pinned chain under pilot-1's fall-vs-depth curve: T\*
  warm start, 0–180 kg payload, 12–13 envs per column, 2000 its (`CHARTER.md` R2 entry; `t1_null_replay.json`). The
  step-8 site stage is a c6x walker, no payload, site DR (PLAN_rev1 Step 8 changes; `SYNTHESIS.md` §1 row 5). The
  memo adopts the pilot-2 null's p95 for that walker without saying it must be re-pinned, and the stationarity
  argument ("the null chain settles within a pilot's length") is about the promotion mechanism, not about how long
  a fresh walker needs to move its fall curve. F19's field stage put most of its gain in the first 1000 its
  (above), which supports a 3000-it read for the field-type skills, but hazard crossing has no such prior in this
  campaign.
- **Cost.** "About 11 GPU-h (18000 its × 2.211 s)" counts training time only. Seed A's 22.7–23.4 GPU-h for 23000
  its implies 23000 × 2.211 s = 14.1 h of training and 8.6–9.3 GPU-h of stage rows over eight stages; a kill at
  site iteration 3000 has already paid the s1–c6x stage rows (five stages; the per-stage split is not measured).
  The saving is correspondingly smaller than 23–26.

### 2.5 The cheap discriminators are sequenced after the 22.7 GPU-h commitment

The memo's third "what would change it" bullet (pilot-1 low-band trench row, 0.045–0.065 GPU-h) is the test that
decides whether B4 or loc, both in the locked step-8 spec, caused the only significant regression in the read
(21 : 1). `trench_regression.md` §7–8 names it and two more (es2 of the pair; pilot-2 `model_26500` / `27000`), all
eval-only. The memo's cause ("a gait effect, not the corridor") is also untested by its own discriminator: the
taller, higher-cadence posture is shared with pilot-1 (`trench_regression.md` §4), so if pilot-1's low-band row
shows no regression the gait is not the cause and the keys are. Running ≈ 0.1–0.2 GPU-h of rows before step 8 does
not change the plan's cap arithmetic and removes the memo's largest unknown about the spec it recommends locking.

### 2.6 Under (d) the blocker machinery stays in the spec with its purpose removed

Option (d) keeps "step 8 as locked": corridor slack, latch, yaw twin, BLOCKER_W −0.5, B2. If the teacher is no
longer expected to stop, these terms cost tracking income on the two blocker columns (GB TRUE on 0.53–0.59 of
moving steps on dense tiles, PLAN_rev1 B1 table; risk 1 over-refusal) for no expected gain, and B2 keeps lifting
the blocker columns to level ≈ 5 (`curriculum2.md` §1), where `reward_collision` worsened in pilot-2 (−0.0077 →
−0.0120, `blockers2.md` §1). The memo does not weigh blanking `KRABBY_SITE_SLACK_GEOM` (a spec-value knob, re-lock
at R7, no code move) against keeping the terms as a free second test of stopping under v2. Either is defensible;
neither is considered. Likewise (d) prices the command layer at 0 GPU-h and names no replacement gate: once gate e
keeps only its relative lines, nothing in step 9 measures refusal at all.

### 2.7 "Running 8000 its instead of 2000 changes nothing. The null reads 0.082 m" is tautological

The null chain has no skill gain by construction (`CHARTER.md` R2 entry: "a null (no skill gain) fall model"). Its
stationarity shows the promotion mechanism cannot lift a column without a skill change; it says nothing about
whether 8000 its would produce one. The same applies to "the null meets T1 in 0 of 4000". The memo's T1 heading ("a
skill ceiling, not the curriculum") is right; the sentence quoted is not evidence for the forecast it sits under.

### 2.8 Smaller points

- **LR mechanism wording.** `Loss/learning_rate` (end-of-update LR) sits at exactly 1e-5 at the end of most pilot-2
  iterations (first-30 trace in `tf:pilot2`), with within-update ×1.5 bursts giving the 1.9e-5 mean: the
  per-minibatch controller (`ppo_with_extractor.py:1104-1107`) is dividing against the floor in late epochs, not
  idling inside a dead band. The conclusion ("LR near the floor") stands; the implication for option (e) is that the
  lever is `KRABBY_PPO_DESIRED_KL` / `KL_STOP` (`motion_knobs.py:278-283`), not an LR floor, with gate-a risk.
- **A run-wide degradation is not foregrounded.** Pilot-2's `crab_failure` rose 0.260 → 0.272 → 0.367 → 0.382 by
  500-it window and `Train/mean_reward` fell 58.1 → 52.9 → 53.8 after its 500–1000, at a constant flat level
  ≈ 5.2–5.9 (`MEMO_CRITIQUE_f19_p2a.json` → `pilot2`; pilot-1 0.31 → 0.42, `tf:pilot1`); F19's p2a stage went the
  other way. The shallow-trench loss, the ledge_down −0.04 / −0.08, the +0.084 blocker-row falls and the late level
  slide of every hazard column may be one phenomenon (site training degrades this warm start) rather than three
  causes. The memo files it under "not known" and then forecasts per cause.
- **Pilot-1's "0.147" fall rate** and the memo's "V = 1.00" for T\* are both under the redefined V (any step of the
  TRUE run inside v1 ≥ 0.5 s before the crash; `report_onset_as_written` reads 0.081 / 0.072). The redefinition was
  frozen before pilot-2 trained (CHARTER R2 decision 1, R3 re-freeze `5762766f…`), so it is legitimate; worth
  stating in the memo because V = 1.00 is what makes R2 binding.

## 3. Options the memo missed or under-priced

1. **Eval-only discriminators before locking step 8** (≈ 0.1–0.2 GPU-h): pilot-1 `model_27991` on
   `site_trench_d00_03__omni` and `site_ledge_down_d00_03__omni`; es2 of the pilot-2 / T\* trench d 0–0.3 pair; es2 of
   the pilot-2 blocker row (issue 2.3). Each is one `site_row.sh` / `gate_row.sh` call at code_sha 525161a7.
2. **Re-pin the T1 null for the c6x start** (CPU) before adopting the 3000-it line, or state the line as "at or
   below pilot-2's own 0.075 / 0.063 m" and own that it is a relative test.
3. **Decide the blocker terms' role under (d)**: blank `SLACK_GEOM` (spec-only) or keep them as a free v2 test, and
   name the replacement refusal measurement for the layered system (the rec-4 FS / FU rows already exist in
   `episode_probe`).
4. **Use the F19 p2a stage as the positive control** in the blocker diagnosis (same optimiser numbers, learned the
   field) and re-rank cause 1 to "sample share and v1 scan use", which points at option (e)'s `KRABBY_SITE_MIX` half
   more than at its optimiser half.
5. **Price a kill at site iteration 3000 with the s1–c6x stage rows included**, and say whether a killed seed A can
   restart its site stage from the c6x head (PLAN_rev1 Step 8 changes: "not checked").

## 4. What the memo gets right that I checked

Every number in §1; the slack cannot fire on trench tiles (`site_task_math.py` BLOCKER_KINDS (7, 8), eval rasters
kinds {0, 2}, `trench_regression.md` §5); pilot-2's blocker-row behaviour is unchanged from T\* and pilot-1 (ratio
0.956 / 0.973 / 0.957; paired pilot-2 − pilot-1 +0.0003 ± 0.0079); the T1 columns sit inside the null band
(z −0.66 / −1.15); "M missed: trench" is a coin flip (null meets M in 0.525–0.543); the budget arithmetic; that (a)
breaks the cap and (b) adds margin only where GB misses; that the +3000 extension stays dropped.

## Not measured here

es2 of any pilot-2 row; any second seed; pilot-1 low-band rows (they do not exist); per-stage row cost of the chain;
the F19 p2a stage's field_hard rows (its learning is read from tfevents only); whether the step-8 walker's fall
curve differs from pilot-1's; per-step twin rewards inside Kit.
