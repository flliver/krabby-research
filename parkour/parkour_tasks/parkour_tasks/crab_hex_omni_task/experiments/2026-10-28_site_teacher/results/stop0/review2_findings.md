## code F1 [blocking] guarded() 'fn' keyword collision: STOP 1 crashes (exit 3) and the secondary report is always INCOMPLETE

**claim**: readout.guarded is defined as guarded(section, fn, *args, **kw). The new calls pass the success statistic as fn=: guarded(..., compare, ..., fn=gate_b_fn(ctx)) in stop1_mode (gain, history gain) and in secondary_report. Python binds fn twice, so the TypeError is raised while the call is being bound, outside guarded's try.

**failure_scenario**: readout.py --stop1 raises TypeError at line 1176 (res['gain']), which main() turns into exit 3 with no STOP-1 verdict. At step 9, gates es12 'secondary' always reads INCOMPLETE ('guarded() got multiple values for argument fn'), so the report-only comparison never runs. The history-rule gain at line 1208 has the same bug. The unit test only covers secondary with an empty row list, and nothing covers stop1_mode, so all 47 tests pass.

**evidence**: Ran on the real SITE6_tstar rows (scratchpad/fixreview_impl/s10.py) with a thresholds file frozen from stop0_preview2 + thresholds_draft (names.pilot = names.new = SITE6_tstar). RO.main(['--stop1', ...]) printed 'TypeError: guarded() got multiple values for argument fn' and returned rc 3. secondary_report returned {status: INCOMPLETE, why: [... TypeError ...]}. After monkeypatching guarded to take func, stop1 ran (gain OK, ablation_gap OK, saliency FAIL, blocker crash 0.905 / 0.905) and secondary gave numbers for all 5 rows.

**proposed_fix**: Make guarded's callable parameter positional-only and rename it: def guarded(section, func, /, *args, **kw). Add unit tests that run stop1_mode, plus secondary_report with at least one secondary row, on synthetic stamps.

**SKEPTIC** refuted=False sev=blocking

I could not refute this. readout.py:337 defines `guarded(section: str, fn, *args, **kw)`. Three new call sites pass the statistic as a keyword also named `fn`:
- readout.py:847, in `secondary_report`: `guarded(f"{sc} {name}", compare, ..., fn=fn)`
- readout.py:1176, in `stop1_mode`: `guarded("gain", compare, ..., fn=gate_b_fn(ctx))`
- readout.py:1208, in `stop1_mode`: `guarded("history gain", compare, ..., fn=gate_b_fn(ctx))`

Python binds `compare` to `fn` by position and then sees `fn=` again, so it raises `TypeError` while setting up the call. That happens before guarded's own try/except runs, so the error propagates to the caller.

- **STOP 1:** `stop1_mode` has no handler of its own, so the error reaches `main()` (readout.py:1247), which exits with code 3 and gives no verdict.
- **Secondary report:** `secondary_report` fails on the first row it has. It can only read INCOMPLETE if a caller further up catches the error. Either way the report-only comparison never produces numbers.

The direct (unguarded) `compare(..., fn=...)` calls at readout.py:807, 1020 and 904 are not affected. The unit tests miss the bug because no test calls `stop1_mode`, and `secondary_report` is only tested with an empty `secondary` list, so the loop never runs.

The smallest fix is to rename guarded's callable parameter and make it positional-only: `def guarded(section, func, /, *args, **kw)`, and use `func` in the body. No call site needs to change.

Better fix: Change the definition to `def guarded(section, func, /, *args, **kw): ... return func(*args, **kw)`. No call site needs to change. Add unit tests that run `stop1_mode` on synthetic stamps and run `secondary_report` with at least one row in `secondary`.

## code F2 [major] Gate c (and STOP 1's ablation gap / history-rule gap) still use plain completion, so the refusal hole now reaches c

**claim**: Gate b's gain is now completed AND crossed. ablation_gap() still calls compare(who, who, ..., abl_b=True) with the default fn=eps (completion). This covers gate c es1-2, the es3-4 confirmation, replication, STOP 1's ablation gap and the history rule's flat-gap CI. So c still measures how much the scan helps completion, not how much it helps the gain.

**failure_scenario**: Say the new teacher on trench crosses in 40 % of episodes with or without the scan, so the crossings are blind. With the scan it stops at the rim in the other 60 % and completes; blinded it walks in and falls. Then b's success gain is 0.40 vs T*'s 0 (PASS) and c's completion gap is 1.0 - 0.4 = 0.6 (PASS), so the row 'a ∧ b ∧ c → terrain-responsive' fires. Measured on success, the gap is 0 and the correct row is 'c fails: the gain came from a blind strategy'. The history rule mixes the two statistics the same way (gain on success, gap CI on completion).

**evidence**: readout.py:862-863: ablation_gap -> compare(ctx, who, who, scenarios, ess, abl_b=True), so fn=eps. gate_c, stop1_mode (res['ablation_gap'], history 'ah') and replication all go through it. On T* both statistics give a gap of 0 on trench / ledge_down, so nothing measured so far tells them apart.

**proposed_fix**: Before freezing, compute the primary-row ablation gaps on gate_b.statistic (ablation_gap(..., fn=gate_b_fn(ctx))) and report completion beside it. Keep suite_surv for the suite validity, and record the choice in CHARTER STOP 0.

**SKEPTIC** refuted=False sev=major

I checked this against the code and could not refute it. `ablation_gap` (readout.py:862-863) calls `compare(ctx, who, who, scenarios, ess, abl_b=True)` without passing `fn`, so it falls back to `fn=eps`, which is plain completion. Everything that reads the perception gap on primary rows goes through it:
- `gate_c`, on both the es1-2 path and the es3-4 `confirm` path;
- `replication_mode`, through `gate_c`;
- STOP 1's history-rule gap (`ah = ablation_gap(...)`, line 1209). On the next lines its paired gain `gh` uses `fn=gate_b_fn(ctx)`, so the rule compares a success gain with a completion gap.

`gate_b` and `secondary_report` were switched to `success_of`; `gate_c` was not. No CHARTER, DESIGN or make_thresholds text records completion as a deliberate choice for gate c. The make_thresholds docstring lists the STOP-0 read-out definitions: gate b's statistic, gate c's validity verdict, gate e's dead set and gate d's classes. Nothing in it covers gate c's gap statistic, and thresholds_draft.json has no `gate_c.statistic` key.

The PLAN ties c to b's gain. The rule "a ∧ b, but c fails → the gain came from a blind strategy" only makes sense if c's gap is measured on the same per-episode statistic as b's gain. The same goes for settled 6, where the history rule needs gain ≥ 0.10 with a gap CI upper bound < 0.10.

The failure scenario holds:
- With the scan, the teacher crosses 40 % of the time and stops at the rim the other 60 %: completion 1.0, success 0.4.
- Blinded, it crosses 40 % and falls 60 %: completion 0.4, success 0.4.
- c's completion gap is 0.6, so c passes. The success gap is 0, so the crossing is blind.

The refusals that gate b's fix removed from the gain still count toward the perception gap. This is exactly the refusal hole the fix was meant to close.

Points that do not weaken the finding:
- d would probably pass too, since stopping at the rim does respond to the scan, so the teacher could still be labelled terrain-responsive.
- On T*'s current rows the two statistics both give a gap of about 0, so no measured number tells them apart yet. The finding is about a definition that has to be fixed before the freeze. That makes it pre-registration-critical, but the fix is cheap and runs on CPU only.

Some uses of eps are correct and should stay:
- `suite_gap` stays on `suite_surv`.
- The STOP-0 validity rows (suite_surv / eps on field_light, line 1019) are flat-gap checks on rows with no hazard.
- `stop0_row`'s "flat gap measured" check only needs the gap to exist.

Better fix: Add `gate_c.statistic` to the thresholds template, defaulting to gate_b's statistic (`completed_and_crossed`), and resolve it through `SUCCESS_FNS`.

1. Give `ablation_gap` a `fn` parameter and default it to that statistic: `ablation_gap(ctx, who, sc, ess, fn=None)` → `compare(..., abl_b=True, fn=fn or gate_c_fn(ctx))`.
2. In `gate_c`, compute both teachers' gaps on that statistic. Add a `completion_report` gap (fn=eps) beside it as report-only, mirroring gate_b.
3. In `stop1_mode`, read the history-rule gap `ah` and `res['ablation_gap']` on the same statistic as `gh` and `res['gain']`.

Leave these as they are:
- `suite_gap` (suite_surv);
- the STOP-0 field_light/suite validity rows (eps / suite_surv);
- `stop0_row`'s "flat gap measured" check. Optionally report T*'s success-statistic flat gap there too.

Then:
- Add a unit test showing a rim-stopping scenario that passes c on completion but fails on success.
- Record the choice in CHARTER STOP 0 and in the make_thresholds docstring before `--freeze`.

## code F3 [major] The like-for-like launcher / recorder / spawn check is missing from gate e, gate a's suite line and STOP 1's blocker read

**claim**: pairing_problems() runs only inside compare(). gate_e builds its own A/B dicts and checks only build_problems plus the step-0 death sets. gate_a_suite and STOP 1's blocker_crash_es1 have no pairing check either. CHARTER introduced the like-for-like rule because a ULP shift in a reported force can flip a thresholded contact quantity, and gate e's crash-force threshold is exactly that kind of quantity.

**failure_scenario**: T*'s blocker es1 row ran with site_row.sh --banks and es2 crash-only. If the new teacher's blocker es1 row runs without --banks (or es2 with them), gate e still pairs the rows and returns PASS / FAIL instead of INVALID. If the pilot's blocker row runs under different recorder args, STOP 1 reads its crash-rate drop silently. A suite es1 row without banks would also go unflagged in gate a.

**evidence**: readout.py:944-985: gate_e calls build_problems(*A.values(), *B.values()) only. gate_a_suite (744-768) and stop1_mode's blk loop (1181-1187) have no pairing call. Real rows: SITE6_tstar site_blockers es1 tp_row rec_args ['--banks'], es2 []; suite es1 ['--banks'], es2 []. pairing_problems does catch these mismatches where it runs: T* vs nrec field_hard gave 'launcher / recorder differ (TP gate_row.sh None vs site_row.sh [--banks])'.

**proposed_fix**: In gate_e and gate_a_suite, call pairing_problems({(sc, es): A[es]}, {(sc, es): B[es]}, cross_teacher=True). site_blockers starts with site_, so it also gets the terrain / spawn check. Do the same for STOP 1's pilot-vs-T* blocker pair. While there, apply the step-0 exclusion to blocker_crash_live's reported fall_rate too (it still counts the dead episodes).

## code F4 [major] The freeze guards can be bypassed: they trust the STOP-0 read's own pass flags and do not tie it to the draft being frozen

**claim**: freeze_problems accepts any non-empty validity_control whose entries are status OK with pass True. It does not require both suite__omni and field_light__omni, and it does not recheck gap <= 0.05. It also never compares stop0['roots']['thresholds_sha256'] with the sha of the draft it freezes, so primaries and qualification computed under one thresholds file can be frozen into another.

**failure_scenario**: A STOP-0 JSON read with validity_rows = [field_light__omni] only (the suite validity never read) freezes. So does one read under a thresholds file with a larger validity_gap_max, where a 0.2 gap carries pass True. A STOP-0 read against an older draft (different ladders, candidates or crash_n) also freezes, with 'qualifies' taken from the old draft and lines from the new one. CHARTER requires that freeze refuse without the gate-c validity control.

**evidence**: scratchpad/fixreview_impl/s8.py on stop0_preview2.json: with validity_control = {field_light: OK, pass True} only, freeze_problems returned []. With both rows OK, pass True and gap.diff 0.2, it also returned [] and freeze() produced primary [site_trench__omni, site_ledge_down__omni]. The preview's roots.thresholds_sha256 (4fc5f93a...) is available but freeze never reads it. On the current preview the guard does refuse correctly (both validity rows INCOMPLETE).

**proposed_fix**: In freeze_problems: require set(validity_control) == {'suite__omni', 'field_light__omni'}. Recompute pass as gap.diff <= 0.05 + 1e-12 and ignore the read's flag. Require stop0['mode'] == 'stop0' and stop0['roots']['thresholds_sha256'] == sha256 of the draft file. Require set(stop0['candidates']) == set(draft['candidates']).

## code F5 [minor] Freeze does not require a numeric T* success on the primaries, so a crossed_of failure would surface only at step 9

**claim**: stop0_row wraps the T* success in guarded(), so a KeySetError from crossed_of (spawn farther than 0.5 m from a tile origin, or a NaN cross_r) becomes an INVALID dict while the row still qualifies. freeze does not look at it. The same failure would make gate b INVALID at step 9.

**failure_scenario**: A primary whose T* rows trip crossed_of freezes cleanly. Gate b and STOP 1's gain then read INVALID on every attempt.

**evidence**: s8.py: setting candidates.site_trench__omni.tstar_success_completed_and_crossed to {status: INVALID} still gave freeze_problems == []. On the real rows all candidates are numeric (0.0), so nothing is wrong today.

**proposed_fix**: freeze_problems: for each qualifying candidate, require tstar_success_completed_and_crossed to be a float.

## code F6 [minor] The ledge_down drop rule does not change the class on T*'s bank: every on-pad moving state is a hazard

**claim**: On ledge_down the v1 window (x ±1.2 m, y -1.7..1.6 m) always reaches past the pad edge. The drop rule therefore classifies every moving state with the root on the pad as hazard, the same set the old 'pad pixel' rule gave. The contrast moved from 1.032 to 1.015 because of the moving filter and the reference-pool change, not the drop rule.

**failure_scenario**: Whoever reads gate d on ledge_down assumes 'hazard' means 'drop in view, as distinct from standing on the pad'. In practice it means 'on the pad, moving'. This is consistent with the stated definition, so record it rather than change it.

**evidence**: s5.py on SITE6_tstar ledge_down es1: 7284 states, 2484 moving. Root on KIND_LEDGE: 7281 states, 2481 moving, and all 2481 are hazard (0 clean, 0 neither). Only 3 moving states have the root off the pad. On trench, the v1 window gives 3502 hazard / 5009 clean, against 8511 / 0 under v2, so the common window does matter there.

**proposed_fix**: Record in CHARTER that on ledge_down the hazard class equals the moving on-pad states (the drop is always in the v1 window). No code change needed.

## code F7 [minor] Gate d does not check that the two probe files share a definition and a reference bank, and the ref-bank width is unchecked

**claim**: gate_d reads only saliency.contrast from the two JSONs. It does not compare saliency.definition, reference_pool.dir, or bank against the stamps ctx resolves. probe_row checks the width of the row bank but not of the reference bank.

**failure_scenario**: The pilot (v1, width 1149, the same as T*) can be probed with T*'s suite bank and run silently. Its reference pool is then T*'s rollout states, not its own suite es1 states. A T* or new probe file regenerated with a different probes.py definition would also be compared without any flag. A v2 network given a v1 bank fails loudly (1924 vs 1149), so only same-width networks are exposed.

**evidence**: probes.py probe_row: the width check covers x only, not rx. readout.gate_d (913-936) compares contrasts only. The current T* files carry reference_pool.dir = SITE6_tstar/suite__omni/seed001/2026-10-29_05-26-23/site_rec and the new definition block.

**proposed_fix**: In probe_row, refuse an rx whose width differs from layout.width. In gate_d, require equal saliency.definition in both files, and require reference_pool.dir and bank to be under lr/names[who]/... (the suite es1 stamp and the row's es1 stamp) for each side.

## code F8 [minor] Site _flat twins without site_rec make gate c INCOMPLETE, and only at step 9

**claim**: pairing_problems calls _layers() on both rows of every site_ pair, including the same-teacher ablation pair, so a flat twin with no site_rec/layers.npz raises FileNotFoundError. compare does not catch it, and guarded reports gate c INCOMPLETE. T*'s non-site flat twins (suite_flat es1, field flat) were run by gate_row.sh with no site_rec; only its site flat twins used site_row.sh.

**failure_scenario**: A step-9 queue that launches the new teacher's site _flat twins through gate_row.sh (the T* suite / field flat pattern) gives gate c INCOMPLETE at step 9, and the rows must be re-run.

**evidence**: SITE6_tstar suite__omni_flat es1 tp_row: by 'TP gate_row.sh', no site_rec. site_trench__omni_flat es1: site_row.sh, rec_args [], has site_rec/layers.npz. readout.py:663 _layers(sa), _layers(sb) is called unconditionally for site_ keys.

**proposed_fix**: Have the step-9 queue's dry run assert that every site_* row (twins included) launches through site_row.sh. Optionally make pairing_problems report a missing layers.npz as an explicit pairing problem.

## code checked_ok

- crossed_of / success_of on the real T* rows: raw root_pos_w[0] is exactly the reset spawn (= a tile origin; trench and trench_flat bitwise for the first 2 steps). Completed ramps episodes show no reset jump (max per-step xy jump 0.012 m). T* success is 0.0 on every candidate and ramps succeed below completion, as described. Same rule as site_task_math.crossed (r_max >= cross_r, NaN -> no crossing)
- pairing_problems: T* site rows vs their _flat twins pass (same layers, same spawns), so stop0's flat gaps are OK. It flags real mismatches: T* vs nrec field_hard gives launcher / recorder differ; trench es1 vs es2 gives recorder, kind, tile_d, origins and spawn all differ. It is exempt for same-teacher pairs, as documented.
- step0_dead: the T* blocker deaths (es1 {13,22,27,28,78}, es2 9 envs) have n_steps 1, raw length 1, termination fall, and 1e4-1.6e5 N leg contact force already at raw[0] (the reset state, before any action), with no body on blocker pixels. This is a reset transient independent of the policy, so the equal-set requirement is sound when spawns match. No other site or field row has step-0 deaths. gate_
- probes: the v1 window lies inside v2 (v1 x ±1.2, y -1.7..1.6; v2 ±1.65 / ±2.25), so both networks see every v1 point. moving_mask works on the site_rec banks (vel_command_b present for any layout). The suite es1 bank gives 42000 moving reference states (stand windows w00 / w06 / w07 are 0 % moving). contrast() uses only the reference pool when cls has no 0s. The T* probe JSONs carry the new defini
- gate_c: a missing validity row gives INCOMPLETE and a failed validity gives ABLATION_INVALID. No code aggregates gate statuses through status_of, so the new status strings cannot read as PASS.
- gate_d defaults to gate_d.env_seeds [1]; STOP 1 saliency uses the same default.
- gate_b runs end to end on the real rows (success and completion report, track co-gate on both paths). With F1 patched, stop1_mode (gain on success, blocker crash with the step-0 exclusion, history rule) and secondary_report run on the real rows.
- freeze refuses the current preview (both validity rows INCOMPLETE: stage B still landing; suite_flat es2 stamp incomplete). Primary selection on a forced-valid preview picks trench and ledge_down; secondary = the other 5 candidates; history_rule_rows empty.
- _CACHE is keyed by stamp path (immutable stamps) and env_index; no stale-read path within one read-out process.
## semantics GS-1 [major] Gate b co-gate median still pools refusers, so a real crossed gain can FAIL b and be read as 'no gain over T*'

**claim**: readout.track_ratio_median (scripts/readout.py:696-712) takes the median over COMPLETED episodes (termination schedule_complete), while gate b's gain now counts only completed AND crossed episodes (success_of). Refusers (completed, not crossed) are excluded from the gain but still dominate the co-gate's median when they outnumber crossers among completions; T*'s refusers on its stuck rows read 0.34-0.59 (make_thresholds docstring), far below the 0.70 anchor line that trench/ledge_down will carry (T* completes 0 there, so track_rule falls back to TRACK_ANCHOR). The PLAN's stated purpose of the co-gate ('so a gain cannot come from refusing to move') is now served by the statistic itself; the retained co-gate reads a different quantity and creates a new false-FAIL path that the decision table maps to 'b fails: no gain over T*; HALT'. For crossers it is double-counted: the crossed test needs r_max >= 0.66-0.69 of the ideal 4.66 m path, and on T*'s free-walking rows r_max/ideal runs 0.05-0.10 below the per-episode median hold ratio (field_hard p10: 0.803 vs 0.872), so a crossed completion already implies roughly >= 0.75 median tracking.

**failure_scenario**: Step 9, trench row: new teacher crosses in 30 % of episodes (hold ratios ~0.9), stops safely at the rim in 35 % (ratios ~0.5, like T*'s stuck rows), falls in 35 %. Gain = 0.30 - 0.00 passes every line (pooled >= 0.20, CI, per-row), but the completed-episode median over 65 episodes (35 at ~0.5, 30 at ~0.9) is ~0.5 < 0.70 -> gate b FAIL -> PLAN reading 'no gain over T*', HALT. Same on the es3-4 confirmation path (co-gate now runs there too).

**evidence**: scripts/readout.py:696-712 (median over termination_reason == schedule_complete), 822-831 (co-gate on both paths), make_thresholds.py:19-24 (anchor 0.70; T* stuck-row medians 0.34-0.59). Path reach: scratch /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/fixreview_gate_semantics/path_reach.py: ideal r after fwd/lat_l/diag/back = 2.00/2.66/4.66/3.58 m; trench 3.07-3.12 needs uniform ratio >= 0.659-0.669, ledge_down 3.2 >= 0.686. reject_rate.py on T* ramps/field_hard/field_light (548 completions): r_max < 3.2 in 0 % at median ratio >= 0.90, 3 % at 0.85-0.90, 11-12 % at 0.75-0.85.

**proposed_fix**: Pre-register at STOP 0: the co-gate median is taken over the SUCCESS episodes (completed AND crossed) of the row, and the refusal share (completed AND not crossed) is reported beside plain completion; if main wants a cap on refusals it is its own reported line, not a reason to read 'no gain'. Alternatively keep the completed-episode median but write a PLAN decision row that distinguishes 'gain real, co-gate failed on refusers' from 'b fails'.

**SKEPTIC** refuted=False sev=major

I could not refute it. The mechanism holds in the code, the rows and the training design.

1. `readout.track_ratio_median` (readout.py ~696-712) keeps every episode with `termination_reason == "schedule_complete"`, so it never applies the crossed test. Meanwhile `gate_b` counts only completed AND crossed episodes in the gain (`gate_b_fn` -> `success_of`). The co-gate is then required on both paths (`conds[f"{sc} track ratio >= line"]`, outside the `if confirm` branch). So an episode that completes without crossing (a refuser) adds nothing to the gain but still counts in the co-gate median.

2. The line that would apply is the anchor. The draft thresholds give `site_trench__omni` and `site_ledge_down__omni` `tstar_completed` = 0, `median_used` = false and a line of 0.70. On every row where T* refuses, its completed-episode median is well below 0.70 (ledge_up 0.337, terraces 0.425, rubble 0.555, snags 0.586). So refusal-like episodes do score far under the line.

3. The scenario is plausible, not contrived. The new teacher's own curriculum (DESIGN 7.2, VOID class for pits/trench) never demotes a rim stop: "stopping at the rim holds". Training will not punish refusals on the void rows. A teacher where completed-but-not-crossed outnumbers crossed on a primary row is then a realistic outcome, and the median falls below 0.70 while the crossed gain passes every line.

4. Where it lands: the PLAN says the co-gate exists "so a gain cannot come from refusing to move". The new success statistic already guarantees that. The retained co-gate now acts as a refusal-share veto, and PLAN's decision table reads any b failure as "no gain over T*" -> HALT. That reading would be wrong.

5. Why this matters now, and what limits the damage: this is STOP 0 pre-registration. Changing the definition after new-teacher numbers exist is forbidden ("never re-specify after new-teacher numbers"), so the gap can only be fixed now. On the other side, the failing condition name is written to `out["conditions"]` and the action is "HALT, the user decides". So it is a wrong pre-registered reading plus a lost accept path, not a silent wrong acceptance. That keeps it at major rather than blocking.

The reviewer's secondary "double-counting" point (a crossed completion implies roughly >= 0.75 tracking) I did not re-derive. It is not needed for the defect.

Better fix: Smallest change, made at STOP 0 and recorded in CHARTER:
- Give `track_ratio_median` an episode filter. The gate-b co-gate passes `success_of`, so the median is taken over the row's completed AND crossed episodes, for both teachers. The anchor line stays 0.70.
- Report the refusal share (completed AND not crossed) beside plain completion in `completion_report`, and keep it ungated.
- Add a PLAN decision row: "b gain lines pass, co-gate fails" -> "gain present but tracked poorly", HALT, the user decides. Do not read that case as "no gain over T*".
Dropping the co-gate entirely would contradict PLAN item 6, so it would need its own CHARTER entry. Filtering the co-gate to success episodes keeps a co-gate and removes the refuser path.

## semantics GS-2 [major] Gate d hazard class is degenerate on both primary rows: the v1 window reaches past the pad, so nearly every moving state is 'hazard' and the contrast measures row-vs-suite baseline, not hazard responsiveness

**claim**: The v1 scan grid spans x -1.2..1.2, y -1.7..1.6 (corner 2.08 m from the root), larger than the ledge pad radius 1.7 and reaching the trench inner rim (2.175-2.235 m) from r ~ 0.1. On T*'s ledge_down es1 bank, 2481 of 2484 moving states are 'hazard' under the new drop rule, including 1603/1603 moving states with the root within 0.8 m of the pad centre; on trench, 85 % of the r < 0.8 moving states are hazard and the only 240 no-hazard states sit at r <= 0.23 m. So the numerator is essentially 'all moving states of the row' (most with the hazard 1-2 m away at a window corner) and the denominator is the flat suite. The ratio then reads the site-tile-vs-flat-suite saliency shift plus dilution, not responsiveness to a near hazard: T*'s own site no-hazard states already carry 12 % higher saliency than its suite states (45.5 vs ~40.5), and the reference choice alone moves T*'s trench contrast 0.923 -> 1.003. The PLAN's wording ('phase-matched states with no hazard in the scan window') is met literally but there are no such states on the row, so the 'within-network contrast' is not within-row and is not a fair test for a v2 network trained on rough site tiles.

**failure_scenario**: (a) False FAIL: a new teacher whose scan saliency rises 3x only when the drop/trench is within ~0.6 m (the actionable range) but is unchanged otherwise has its hazard-pool mean dominated by far-hazard states; contrast ~1.3 < 2 x 1.0 -> gate d FAIL -> head accepted without the 'terrain-responsive' label, student blocked pending a question. (b) False PASS: a site-trained v2 network with uniformly ~2x saliency on rough +/-2 cm site tiles versus the flat suite (no hazard responsiveness) reads contrast ~2 >= 2 x T* -> labelled terrain-responsive.

**evidence**: scratch /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/fixreview_gate_semantics/ledge_classes.py on the es1 banks: ledge_down haz 7281 / nohaz 0 / neither 3 of 7284; moving hazard root r p0/10/50 = 0.01/0.16/0.64 m; trench moving hazard 3471, no-hazard 240 (r <= 0.23). results/probes/SITE6_tstar.site_{trench,ledge_down}__omni.es1.json: saliency_means no_hazard 45.49 vs suite bins 36.7-42.1; contrast 1.003 / 1.015 vs legacy 0.923 / 1.032. scripts/probes.py:104-134 (GATE_D_WINDOW, hazard_classes), 256-306 (suite-only reference). Suite = flat terrain, eval/scenarios_omni.yaml:225-236.

**proposed_fix**: Pre-register a distance-graded within-row contrast: hazard state = a hazard cell (trench pixel / drop cell) within d_near of the root or of the leading feet along the commanded direction (e.g. 0.6 m, inside the toe reach); reference = the SAME row's moving states whose nearest hazard cell is farther than d_far (e.g. 1.4 m), phase-binned as now; use the suite pool only as a report-only secondary reference. Record both numbers for T* before any new-teacher probe. This restores the same-terrain control the legacy definition had on trench and makes ledge_down readable (its states at r < 1.1 m become references).

**SKEPTIC** refuted=False sev=major

I could not refute the core claim. I re-ran the reviewer's script on T*'s es1 banks and it reproduces exactly. The v1 grid spans x -1.2..1.2 and y -1.7..1.6, so its corner is about 2.08 m from the root. That is past the 1.7 m ledge pad edge and past the trench inner rim (about 2.2 m), even when the robot stands near the tile centre.

- **ledge_down:** 2481 of 2484 moving states are classed 'hazard', including all 1603 with r < 0.8 m. The 3 'neither' states are at r = 1.72 m.
- **trench:** 3471 of 3711 moving states are 'hazard'. All 240 no-hazard moving states sit at r <= 0.23 m.

So under the new definition (probes.py:104-134 and 286-288), the gate-d numerator is in practice 'every moving state of the site row', and the denominator is the flat suite's moving states. The ratio therefore measures the site-tile vs flat-suite baseline (T*'s own site no-hazard mean is 45.5 against suite 36.7-42.1), diluted by states where the hazard is 1.5-2 m away at a window corner. It does not isolate a response to a nearby hazard.

This also means fix (2) did not achieve its stated aim. The new drop rule replaced 'the pad is the hazard' but still marks essentially the whole pad as hazard, because a drop is in view from anywhere on the pad. The suite reference makes the contrast computable, but the class is still degenerate.

Points that soften the finding without refuting it:
- It meets PLAN's gate-d wording literally ('hazard states ÷ phase-matched states with no hazard in the scan window').
- Gate d only sets the 'terrain-responsive' label and the ask-before-student step; it never decides acceptance.
- Gate c's ablation already tests scan use in general.
- The claim that the reference choice ALONE moved trench from 0.923 to 1.003 is overstated: the legacy definition also differed in window and command filter.

Even so, gate d is the campaign's only hazard-responsiveness measure and it is being pre-registered now, so both of the reviewer's failure modes are live risks. A wrongly diluted FAIL would block the student behind a question; a site-vs-flat saliency shift could PASS and wrongly earn the label.

A smaller fix than the proposed one is enough, and it keeps STOP 0's common-reference choice:
- Keep the v1 window, the moving-only filter and the suite moving pool as the gating reference.
- Add a proximity condition to the hazard class (below).
- Report the within-row far reference as report-only.
- Fix d_near before any new-teacher probe and record T*'s number under it.

Better fix: Change only the hazard class and leave the rest of the STOP-0 definition as it is (v1 window, moving states only, suite moving pool as the gating reference, phase bins):

1. A state counts as a hazard state only if the nearest hazard cell inside the v1 window is within d_near of the root, for example 0.6 m, roughly toe reach. The hazard cell is a trench pixel, or a drop cell more than LEDGE_DROP_M below the root cell.
2. Moving states with the nearest hazard farther than d_far (for example 1.4 m) feed a REPORT-ONLY within-row reference, alongside the existing suite-reference number.
3. States between d_near and d_far are excluded.
4. Before any new-teacher probe, record T*'s contrast under this definition on trench and ledge_down. A rough read of the quantiles suggests a few hundred qualifying states per row: ledge_down r > 1.1 m is above the 80th percentile, and trench r > 1.6 m is near the 90th.
5. Add a unit test that a state at the tile centre of ledge_down is not a hazard state.

## semantics GS-3 [major] Gate e's 'equal step-0 death sets else INVALID' rests on an untested premise and has no exit if it fails at step 9

**claim**: On T*'s blocker rows the dead episodes have n_steps == 1, termination 'fall' with crab_failure at the first step after a spawn contact spike (foot_force_norm 4.5-7.9 kN, leg_contact_force 18-30 kN): one policy action was applied before the check, so a different teacher can in principle flip a marginal env. The rule returns INVALID for ANY set difference (even one env of 100 per seed). The PLAN decision table has no INVALID row for e, and the CHARTER forbids re-specifying after new-teacher numbers, so a single flipped env at step 9 leaves gate e unreadable with no pre-registered recovery (a rerun replays bit-identically).

**failure_scenario**: Step 9 blocker row es2: T* dies at step 1 on envs {3,4,17,27,39,68,79,88,96}; the new teacher dies on the same nine plus env 52 (or on eight of them). gate_e returns INVALID, the gates es12 read carries e = INVALID, the head cannot be accepted ('every accept row also requires e') and no rule says what to do.

**evidence**: scratch /tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/fixreview_gate_semantics/blk_dead.py: es1 dead {13,22,27,28,78}, es2 {3,4,17,27,39,68,79,88,96}, all n_steps 1 / fall / crab_failure True at step 0 of the raw with actions recorded; scripts/readout.py:955-962 (INVALID on da != db); no second policy exists on the blocker row to test policy-independence.

**proposed_fix**: Pre-register instead: exclude the UNION of both arms' n_steps <= 1 episodes at each env seed, pair on the remainder, report both sets and the asymmetry; INVALID only if the union exceeds a frozen share (e.g. 0.15 per seed) or the asymmetric part exceeds a frozen count, and add the corresponding row to the PLAN decision table.

## semantics GS-4 [minor] 'Crossed' at tile_cross_r 4.0-4.1 (pits, terraces, rubble) rejects genuine crossers; fine for the current primaries only

**claim**: The ideal commanded path reaches 4.66 m, so cross_r 4.0 / 4.1 needs a uniform tracking ratio >= 0.858 / 0.879 (vs 0.66-0.69 for trench / ledge_down). On T*'s ramps row (blind-traversable) 20 of 174 completions (11.5 %) with per-episode median tracking 0.79-0.92 end with r_max 3.2-4.09 < 4.1 and are 'not crossed'; on field_hard 6 % of completions at median ratio >= 0.90 and 29 % at 0.85-0.90 would miss 4.1. The current qualifying primaries (trench, ledge_down) are unaffected (0 % of free walkers at >= 0.90, 3 % at 0.85-0.90 miss 3.2), but the same statistic is used for the secondary REPORT rows and would be a major bias if pits / terraces / rubble ever became primary. Note also that on this schedule the trench ring is met obliquely during lat_l (0.61-0.85 m of path inside a 0.33-0.45 m trench), a harder crossing than the training's radial one, which does not affect reachability.

**failure_scenario**: A later STOP-0 re-read qualifies pits (currently 'falls hazard-caused' False) and makes it primary: a new teacher that weaves between pits at 0.80-0.85 tracking is counted 'not crossed' in roughly a third of its completions, shrinking a true 0.40 gain toward the 0.20 line; the secondary report's success column on these rows understates every teacher.

**evidence**: path_reach.py and reject_rate.py (paths above); check_crossed.py output: ramps es1/es2 completion 0.85/0.89, success 0.75/0.79, completed r_max p10 4.06-4.09 vs cross_r 4.1; DESIGN 3.3 R_cross column (4.0-4.1 for pits/terraces/rubble/ramps).

**proposed_fix**: Record it; if any 4.0-4.1 row becomes primary, pre-register a kind-specific crossing radius = hazard outer rim + 0.5 (as trench/straddle already use) rather than the ladder's 4.0/4.1, and report the secondary rows' success with that same radius.

## semantics checked_ok

- success_of/crossed_of use the same quantity as the training curriculum: max over steps of |root xy - tile origin| vs the tile's own tile_cross_r (omni_parkour_event.py:397-400 vs readout.py:261-280), tile = origin nearest the spawn within 0.5 m, NaN cross_r raises (never on a primary).
- 'completed AND crossed' closes the refusal hole on both qualifying primaries: trench cross_r = outer rim + 0.5 on a continuous ring (100 % of rays cross), ledge_down 3.2 > pad 1.7; a rim-stopper or pad-stayer cannot reach cross_r, and a crosser that then falls is not completed.
- Reachability for a careful crosser on trench / ledge_down: the commanded path peaks at 4.66 m after the diag hold; a slowdown confined to the crossing hold never fails it (lat_l-only ratio >= 0.0, diag-only >= 0.20-0.27); only a uniformly slow walker (< 0.66-0.69) is rejected, which the 0.70 co-gate would reject anyway (double count noted in GS-1).
- Gate c: ABLATION_INVALID is produced only after the validity row is OK, is never passed through status_of (which would have rolled an unknown status to PASS), and maps to the PLAN row 'c's new-teacher suite validity fails at step 9: HALT'; a missing validity row returns the compare's INCOMPLETE/INVALID.
- Freeze refusal: make_thresholds.freeze_problems refuses without validity_control, with a non-OK or non-passing T* validity row, with a non-frozen attribution rules_sha256 (a7a00911) or with no qualifying row; current STOP-0 preview is INCOMPLETE on both validity rows (stage B not landed), so freeze is correctly refused today.
- pairing_problems' launcher/recorder rule matches the CHARTER like-for-like pattern as T*'s rows actually carry it (site rows es1 site_row.sh --banks, es2 site_row.sh []; suite es1 --banks; field_light site_row.sh []; field_hard 'TP gate_row.sh' None): no false INVALID as long as the step-9 queue reproduces that per-seed pattern; site rows additionally compare kind/level/tile_d/terrain_origins and 
- Gate d moving mask (|vel_command_b xy| > 0.05) excludes the stand and pure-turn holds and the suite's settle; the ledge_down drop rule as coded (window level < level_at(root) - 0.05) is the attribution's own rule and behaves correctly at the pad rim (states past the rim become 'neither', not hazard).
- Gate e excludes the step-0 deaths consistently from crash and falls rates and keeps paired key sets equal by construction; stop1's blocker read uses the same live-episode crash rate.
- Secondary rows are report-only (secondary_report status REPORT, never in verdicts' pass logic); the FLAG rule cannot misfire on the success column where T* reads 0.00.