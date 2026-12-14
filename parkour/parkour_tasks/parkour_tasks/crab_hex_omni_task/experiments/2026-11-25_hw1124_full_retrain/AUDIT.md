# PLAN.md audit trail (2026-11-25)

Nick asked for the audit with a cap of 3 passes and approved a 4th. It converged on pass 4: the opus·xhigh auditor and
an independent fable·high auditor (claude-fable-5-2) both found nothing blocking. The executor's last edit (the RT
HALT_R accept narrowed to the record's tracking lines, below) was made after pass 4 and has not been re-audited.

## Passes

- **Pass 1** (2 lens-split opus·xhigh auditors; 4 haiku inventories; 3 sonnet probes). 11 distinct blocking findings.
  - The "only the plant changes" premise is false. The apex reward's `GROUND_OFFSET_FROM_ROOT_M = −1.05` is the
    legacy settled root, which mis-aims formation shaping in s1–c6 on hw1124. → Plant-derived (D5).
  - The plant never reaches the stand trainers (`SN_PLANT`), the readers (`clean_env`) or any RSD/RT/P2 env file.
    → Step 2: stamps read in the child, readers take the plant from run_meta, env files swapped together, cd29c2f7.
  - The h_meas ≥ 0.85 stable-at-L line is calibrated on legacy settled 1.064 m. → 0.733 (D6).
  - RSD G1/G2, the RT gate and the student N were restated unlike their reader code. → Restated as coded; TCTL runs
    lazily (D7); RT bands re-frozen from H19's TDR by the RT rule.
  - Stand controls (R, HOLD, Z1, A-mask s17) are legacy S1-era stamps. → hw controls; Z1/A-mask to floor terms (D8).
  - The HALT rule (`--amend`) kept no head and made every gate a non-decision; the success definition was
    unfalsifiable. → accept-chance + stop-and-ask list; success split from the bake question.
  - The dry pass could not see any of the quiet failures. → Realized-dose asserts (planted foot ≈ 0, reader
    constants, start shares, R_h table test).
- **Pass 2** (opus·xhigh). 3 blocking, all in text pass 1 or Nick's answers wrote:
  - h_meas 0.733 not applied inside RSD G1 → "wherever it is read" (D9);
  - the pick code refuses a moved freeze → pick on re-frozen bands (D10);
  - RT G FAIL fell under the blanket accept → TDR fallback (D11).
  - Scope: ground-start port dropped (D12).
- **Pass 3** (opus·xhigh + fable·high). 4 distinct blocking:
  - the post-T\* chain assumed F19's T\* (p3b, 0:180, 135 kg) → envs generated from H19 T\*'s stage; G1 top cell =
    T\*'s ceiling (D13). This one sat in the original text.
  - fallback student recipe ambiguous and branch never dry-run → TDR-student recipe (D15) + forced branches in the
    dry pass;
  - RT HALT_R on a completion line accepted unasked → stop and ask;
  - dry-pass R_h assert failed by legacy R_h itself → narrowed to legacy R_h's same-top value − max(5 pp, 2 SE).
  - Also: empty pick pool → TDR fallback (D14).
- **Pass 4** (opus·xhigh + fable·high): no blocking findings. Converged.
- **Post-pass-4 executor edit (not re-audited):** RT HALT_R auto-accept narrowed to the lines the record overruled
  (track_err, yaw). Any other R line (survival, move_turn, side22, completion, solved kind) stops and asks. The
  record's c1 acceptance covered only track_err / yaw; pass 2 had written the accept wider than that.

Trend: 11 → 3 → 4 → 0 blocking. Of passes 2–3's seven, six sat in text the audit or Nick's answers wrote. No
oscillation.

## Decisions (Nick, 2026-11-25; all as recommended)

- D5: the apex ground offset is plant-derived (≈ −0.90 on hw1124; legacy −1.05 bit-identical).
- D6: the h_meas line is 0.733 m.
- D7: the lazy TCTL arm runs when due.
- D8: Z1 / A-mask s17 fall to their floor terms.
- D9: 0.733 applies wherever the line is read.
- D10: the RT pick uses slopes / ledge_down at their re-frozen bands.
- D11: an RT G FAIL falls back to TDR.
- D12: no ground-start port.
- D13: G1's top cell is T\*'s ceiling; T\* below 90 kg stops.
- D14: an empty pick pool falls back to TDR.
- D15: the fallback student uses the TDR-student recipe.
- Nick also approved the 4th pass.

## Gate check

About 30 gates and rules walked, each restated to match its reader code. Changes:
- Legacy-calibrated lines (h_meas, RT bands, stand controls) were moved, re-frozen, or given hw controls.
- Disagreeing restatements were fixed: G1/G2, the RT recipe and pick, the student N, the s1 early read vs the HALT
  rule.
- Thresholds v1.2 and the RSD lines otherwise stay the bar. A miss reads "cause undetermined" (run_union 0.707 on a
  healthy legacy run).

## Premises

- "Only the plant changes" → false (probes). Plant-derived constants are now ported (D5, the stand starts, the stand
  rows and the eval fallback).
- P1 (gait forms on the measured leg): no evidence beyond legacy c1 walking hw handovers. Early check: any s1 FAIL
  stops (≈ 2.5 h).
- P3 (stand port): checked by the dry-pass start-share assert and the R_h table test.

## Left for implementation (not edited in; check each)

1. K3's R_h table role must point at an hw R_h table read. Table JSONs carry no plant field, so the plant refusal
   cannot catch a legacy table.
2. RT's 135 kg R-completion row (`R_field_light_L135`) and `LEVEL_FILES` are hard-coded. If T\* ≠ 135 kg, make them
   follow D13, or expect the R-completion stop.
3. `rsd_lib.ROD_RATED = (0.028, 0.033)` → from the plant (hw 0.0266 / 0.0335 m/s), else every G1 cell reads
   INCOMPLETE.
4. Keep the legacy −1.05 literal; −(1.064 − 0.017) = −1.047.
5. Give H19's T\* a `KNOWN_CHECKPOINTS` entry. Re-point rsd_train PF4/PF12/PF14, `rt_machinery.train_env_problems`
   and `p2_distill_check` D1 at H19's TDR, not main's legacy params.
6. Keep raw npz until every side22 gate has read it.
7. Stand rows and smokes:
   - RT smoke `SPAWN_Z_M` 1.085 → from the plant;
   - `scenarios_sh.yaml` hold heights (1.346 is refused; 1.064 becomes a raise);
   - ground and rod_min K3 report cells → n/a on hw.
8. Lock and dry spec: `bundled_s1` KeyError; the Task 4 dry spec's `x_replay` against legacy run dirs.
9. Stand control tables: drop the legacy-trained known-bads (Z2d, ST2M, C0R, Amask_old/q) explicitly, or the reads
   go pending or exit 4. The REFS rows must run before SN.
10. Step 8: double-launch and pool the depth-student rows. The class is drawn per launch, so "same day" is not
    enough.
11. Step 9 cross-plant: read the recorded gate JSONs (the readers refuse legacy stamps). The record's "A15+B" stamps
    are the 350 lb body (`A15+B_350lb` on this branch).
12. Dry pass:
    - 20-iteration stand-ins never reach the DR floor, collapse, or the SH premise read; those rest on in-run PF
      checks;
    - "every reader returns a verdict" excludes INCOMPLETE and INVALID.
13. Accept-chance writes `"by": "user"`. Record executor acceptances under D4 in the CHARTER. A walker-floor miss
    accepted as chance predicts a student-selection HALT about 19 h later; run SN/SH meanwhile.
14. Budget: the auditors put the realistic total at ≈ 79–88 h (RT rows ≈ 6 h, fresh stand controls ≈ 3 h, a longer
    dry pass), close to the 90-h stop.
15. Kit DDC quarantine after any kill; the queue-chaining traps (`pgrep -f`, rewriting a running queue, `$!` after
    setsid).
16. Wording, obvious readings:
    - TCTL gets no DR knob;
    - row 3 / step 2 "swapped env files" are superseded by step 4's generated envs;
    - the student WATCH uses the D10 bands;
    - Scope B saves ≈ 20–25 h;
    - "N as coded" on the fallback means TDR is the comparator.

## Size and routing

- Size: 11 steps / ≈ 2430 words (reviewed: 11 / ≈ 1370). All growth is blocking fixes plus Nick's answers; no scope
  flags beyond D12.
- Routing (roster ok): 4× haiku·medium inventory, 3× sonnet·high probe, 6× opus·xhigh auditor, 2× fable·high
  convergence auditor; classification and revisions on main (opus).
- Effort enforcement: per call.
