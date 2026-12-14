# 2026-10-28_site_teacher: experiment record

Recorded on main 2026-12-14. The experiment's full tree is not on main; it is on branch `worktree-sen0581-cameras` at
`2a3e3c51`, under `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher/`.

Tagged on origin 2026-12-14: `exp/sen0581-cameras-site-teacher-2026-10-31` (`2a3e3c51`). The tag keeps this exact tree reachable if the branch is deleted.

- **Outcome:** failed (not accepted). At the step-9 gate read (seed A p3b `model_28992.pt` vs T\*, es1–2) gates a,
  b, c and d FAIL and e passes; Nick decided on 2026-10-31 to close the campaign (decision 4). Nothing was baked,
  bundled or pushed; T\* (F19 p3b `model_25992`) stays the comparison teacher and F19 the omni policy of record.
- **Question:** phase 1 of a construction-site omni teacher: deliver a teacher that (1) clearly beats T\* on
  construction hazards, (2) measurably depends on its terrain perception and (3) does not regress on T\*'s rows or
  payload. It mattered because T\* barely uses its scan (a 10 cm bump moves its actions 0.002–0.010; the camera
  student matched its zero-depth control), its training obstacles are 3–9 cm, its scan is coarse, and two
  observation bugs hid scan layout and payload mass; such a teacher is the prerequisite for a camera student that
  uses its cameras (PLAN.md "Context").
- **What ran:**
  - Plant A15+B (run directories suffixed `_A15pB`; DESIGN.md's FK on the A15+B mount).
  - Code, all default off: `5d5dcde2` (site terrain on `KRABBY_FLAT_TERRAIN_GEOM=site` with ten hazard kinds,
    `KRABBY_SITE_MIX` / `KRABBY_SITE_DIFF`, per-kind curriculum, void / edge / blocker / slack terms, observation
    layout v2 `KRABBY_OMNI_OBS_LAYOUT=v2`, scan ablation, 8 site-DR knobs, tooling), `23e8d9e9` (PLAN_rev1: corridor
    slack `KRABBY_SITE_SLACK_GEOM=corridor`, critic group `KRABBY_SITE_CRITIC_OBS`, `KRABBY_SITE_PROMOTE_RULE=loc`,
    `KRABBY_SITE_LADDER=b4`, `KRABBY_MAX_INIT_TERRAIN_LEVEL` cap 3), `f38af425` (critic sizing). Step-9 rows ran at
    code_sha `525161a7`, eval_sha `4f04a278`, clean tree.
  - Step 6: 45 T\* rows (`scripts/queue_step6.sh`); step 7 pilot (T\* + 2000 its, v1; `scripts/queue_step7.sh`);
    pilot-2 after the PLAN_rev1 re-plan.
  - Step 8 seed A, seed 19, from scratch on layout v2: `pipeline.py run --spec chain/pipeline_site.yaml --run A`
    (s1 → c4 → c5 → c6 → c6x → site stage p2a, 8000 its → p3a → p3b).
  - Step 9: 78 rows via `scripts/launch_step9.sh` / `scripts/queue_step9.sh`, read by `scripts/readout_v1_2.py` on
    `thresholds_site_v1_2_fill9.json`. GPU ≈ 40.9 of a 60 GPU-h cap.
- **Result:** (REPORT.md "Step-9 gate read")
  - a: field_hard es1–4 0.895 vs T\* 0.8875 (pass); field_light / ring_obst / field_turn, shallow trench and
    ledge_down d 0–0.3, side22 and payload 135 kg pass; suite `track_err` back FAILS (ratio 1.135 × command vs T\*
    0.989; worse 0.1233 against R 0.0617).
  - b: trench and ledge_down completed AND crossed 0/200 for both teachers (line: pooled ≥ +0.20).
  - c: flat-ablation gap 0 / 0 (nothing to ablate). d: scan-saliency contrast 0.685 / 0.701 vs T\* 0.988 / 1.012
    (line ≥ 2 × T\*). e: blocker crash 0.860 vs 0.903, falls 0.177 vs 0.167 (pass, relative lines only).
  - Report-only low band: ledge_down d 0.3–0.6 0.59 vs 0.29 (+0.30 [0.23, 0.37]), real and not a speed effect.
  - Kept results on the branch: `results/step9/` (`gates_es12.json`, `lowband_new.json`, `sitedr_report.json`,
    `classes.json`, `b_fail_diagnosis.json`, `diagnosis/`), plus `results/stop0/`, `stop1/`, `stop1b/`, `step8/`
    and others. Seed-A checkpoints (unbundled) under
    `.claude/worktrees/sen0581-cameras/parkour/logs/rsl_rl/crab_hex_omni_{flat_walk,teacher}/2026-10-3*_seed19_X0*_A15pB`;
    rows under `/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/rows/lr/` (REPORT.md "Artifacts").
- **How we know:** the gates were frozen at STOP 0 before any new-teacher number (`thresholds_site_v1.json`
  `98f2ea0a`, later v1.1 / v1.2 / fill9, none edited after freezing); the PLAN decision table reads "b fails" as not
  accepted, CPU diagnosis, HALT. An independent re-derivation reproduced every step-9 value (0 diffs). The diagnosis
  (`b_fail_diagnosis.json`) found the curriculum never reached the eval band: the primaries read d 0.6–1.0 = levels
  5.4–9, while no primary held a mean level above ≈ 2.0 over all 14 000 hazard iterations; promotion was a driftless
  walk at the floor (up-votes capped near 0.33). Both teachers walk blind into the hazard; 800 / 800 primary episodes
  fall at the hazard ring.
- **What it means:** the site stage produced a faster, slightly more capable walker on low hazard rungs, not a
  terrain-responsive teacher. The bottleneck is the curriculum, not the plant or the gates. Stopping for blockers was
  not learned (both teachers crash in 86–90 % of blocker episodes; e passes only because its line is relative).
  Whether any gain uses the scan is unknown. Along the way Nick accepted p3a's HALT with disclosure (decision 1) and
  overrode the p3b 0-kg precondition to run step 9 (decision 3); seed B and es3–4 never ran.
- **Don't repeat / try instead:** (REPORT.md "Lessons for a follow-on")
  - Gate on the band the curriculum reaches, or make reaching it a precondition; make the stall monitor default to
    stop (it fired at site it 3000 and 6000 and the default "continue" let ≈ 8.5 GPU-h of payload stages run).
  - Make crossing reachable on hazard tiles (P(cross) 0.40–0.45 today), promote on a windowed success rate, demote
    only on hazard-caused falls; raise the primary column share above 1/20; carry terrain levels across resumes.
  - Add hazard-progress or crossing income (the void penalty, ≈ −0.01 per episode, does not count); clamp or cap the
    progress term per category (back overshoot 1.135 ×).
  - Drop the cross-layout gradient-contrast line (gate d); pre-register `_flat` twins with banks on rows off floor
    and ceiling, and add a behavioural anticipation measure (slowdown or stop before the rim; 0–0.5 % today).
  - A perception teacher needs hazards where the scan must change the action (stop / detour commands, rewarded foot
    placement on wide trenches). Change the config before any rerun: same-seed training replays bitwise.
  - Don't reuse the frozen ledge attribution rule on ledges; STOP 0's qualification rule cannot qualify step-up or
    clutter kinds.
- **Source records:** `REPORT.md`, `CHARTER.md`, `DESIGN.md`, `PLAN.md`, `PLAN_rev1.md`, `CHANGELOG.md`, `LOG.md` (all
  under the branch path above).
