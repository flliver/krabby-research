# Step-9 HALT: options read (site teacher, 2026-10-31)

CAMP = crab_hex_omni_task/experiments/2026-10-28_site_teacher

## Decision rows that apply
- PLAN.md:335 "b fails | no gain over T* | not accepted; CPU diagnosis; record; HALT, the user decides" (binding row).
- a FAIL also blocks acceptance: CHARTER.md:909-912 (decision 2), 943, 981 ("seed A cannot be accepted as the head,
  and seed B does not launch"). PLAN.md:336 (b∧c but a fails) does not match (b failed) but leads to the same HALT.
- c fail: PLAN.md:334 "a ∧ b, but c fails" (the pre-registered remedy row) does NOT match (b failed). c validity OK
  (suite gap -0.0005), so PLAN.md:332 does not fire.
- d fail: only matters inside an accept row (PLAN.md:333); moot.
- e PASS (relative lines only; absolute line dropped by STOP 1b decision 1, CHARTER.md:697-701, reopened settled 9).
- PLAN.md:339 every accept row needs e + es3-4 confirmation + seed-B replication. PLAN_rev1.md:122 keeps gates and
  decision rules unchanged.
- es3-4: CHARTER.md:957-961 (decision 3) runs them only if b AND c pass at es1-2; queue log line 277
  "Q9 ES34 allowed=no"; queue_step9.sh --block es34 refuses (CHARTER.md:1045). NOT allowed.
- Seed B: PLAN.md:289-290 launches only after es1-2 AND es3-4 pass a, b, c, e; settled 7 (PLAN.md:81). NOT allowed.
- Remedy: PLAN.md:354 / settled 5 (one remedy max; cap = stop, record, ask). No remedy is pre-registered for a b fail.
- Pre-registered next: CPU diagnosis of the b fail (0 GPU-h) -> record (CHARTER + LOG) -> HALT, user decides.
  If the user closes: step 10 (PLAN.md:301 / PLAN_rev1.md:429 R11): REPORT, CHANGELOG, LOG, memory, local commit, no push.

## GPU ledger
- Before step 9: ≈ 36.1 (CHARTER.md:945; 12.3 before step 8 per CHARTER.md:819 + step 8 seed A 23.75).
- Step 9 queue (queue_step9.log): start 16:16:23 EDT, QUEUE_STEP9_DONE / log mtime 21:04:06 EDT = 4 h 47.7 min = 4.80 h
  (Isaac 16:16:35 -> 21:01:36 = 4.75 h for 78 rows, mean 0.061 GPU-h/row; CPU tail ≈ 2.5 min). Projection was 4.5-5.7.
- Total ≈ 40.9 / 60. Remaining ≈ 19.1. Seed B reserve (13.4) no longer needed.

## Options
1. Close now (step 10). 0 GPU-h. T* (F19 p3b model_25992) stays the teacher; F19 stays the omni policy of record.
   Kept: default-off code (site terrain/kinds/blockers, obs layout v2, site DR, site critic obs, blocker terms),
   tooling (site_rec, readout*.py, probes, step9_envs, queue scripts), manifests, thresholds v1/v1.1/v1.2/fill9,
   chain spec + locks + chain/A gates/halts, results/, SITE9_new lineage checkpoints in logs/ (not bundled),
   rows under outputs/site_teacher (episode npz untracked). Nothing baked.
2. Report-only GPU add-on: _flat twins of the low-band rows. No manifest has them: site_lowband.spec.yaml says
   "No _flat twins"; make_site_manifest.py extra_rows write no twins and EXTRA_ROW_ENV_KEYS = (KRABBY_SITE_LADDER,).
   Needs a new spec/manifest (or an extra_rows twin option with --check byte-identity of the 3 existing manifests),
   a small queue, a CPU read; all under CAMP -> outside CODE/EVAL_PATHSPECS, so code_sha 525161a7 / eval_sha
   4f04a278 and pairing hold. Rows: 4 kinds x es1-2 x 2 teachers = 16 (site_row.sh, no banks, like-for-like).
   d-band rows measured ≈ 4.0 min = 0.067 GPU-h -> ≈ 1.1 GPU-h (1.9 at PLAN's 0.12). Minimal 8 rows (trench d00_03 +
   ledge_down d03_06, both teachers) ≈ 0.55. Primary _flat twins already exist (both 0/0: uninformative).
   Cannot change any verdict; lines (gap, ≤ 0.04 not read) fixed before numbers.
3. Follow-on campaign on the hazard-curriculum stall. Not pre-registered: new plan + audit (plan-audit skill).
   Must change config (same-seed replays bitwise) and also fix the back overshoot (gate a). From c6x model_14995:
   site 7.6 + p3a 3.9 + p3b 4.6 + step-9 rows 4.8 ≈ 21 GPU-h, +≈ 3 if code_sha moves (T* rows re-run) -> 21-24 > 19.1;
   seed B +13.4. So: a new cap (reopens settled 5) or a staged screen: site stage only + primaries/field_hard rows vs
   T* ≈ 8-9 GPU-h to learn whether the primaries climb toward the 5.4-9 band before paying for payload stages.
   Also check plant reach (fk_reach.json, PLAN risk "plant reach limits") so the upper band is reachable at all:
   T* is 0/200 there too.
4. Others: (a) CPU-only (0 GPU-h, ≈ 2 min): probes.py on the 4 low-band es1 banks per teacher (all 8 exist, own suite
   es1 ref banks exist) = saliency + flat counterfactual, report-only; pairs with the pre-registered b CPU diagnosis.
   (b) Pause without closing (resumable). (c) lit-review on hazard-curriculum stall before option 3.
