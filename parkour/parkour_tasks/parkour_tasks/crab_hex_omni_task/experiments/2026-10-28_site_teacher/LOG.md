# Construction-site teacher — LOG (execution record)

Decisions live in `CHARTER.md`; this file records what ran, where its output is, and what it cost.
Outputs root: `/home/nickmagus/krabby/krabby-research/parkour/outputs/site_teacher/` (logs/, smokes/, neutrality/,
rows/lr/). GPU-h are wall-clock hours of the one Isaac process.

## Step 6 — GPU measurement (2026-10-28 23:31 → 2026-10-29 03:07, ≈ 3.4 GPU-h)

| Queue run (`scripts/queue_step6.sh`) | Log | Result |
|---|---|---|
| smokes, try 1–3 (23:31–23:36) | `logs/queue_step6_A.try{1,2,3}.log` | obs_dump expectation errors (check-script fixes ed41d30f, cdde9ecb, d2e809a1) |
| smokes + neutrality, try 4 (23:37–00:02) | `logs/queue_step6_A.try4.log` | smokes PASS; neutrality classes PASS; site_rec pair FAIL (1 ULP) → two-tier rule (f79d978e) |
| `--stage neutrality,A --from neu.reccmp` (00:09–01:52) | `logs/queue_step6_A.log` | pair PASS; stage A 25 T* rows rc 0 |
| `--stage B pits trench ledge_down ledge_up terraces snags rubble` (01:52–03:07) | `logs/queue_step6_B.log` | 20 rows rc 0 |

Rows: `rows/lr/SITE6_tstar/<scenario>/seed00k/<stamp>` (T* = `model_25992.pt`, Student-Play `--policy-role
teacher`, code_sha `f996a87d…`, eval_sha `7c561db4…`). Stage A: the 10 site kinds es1 (`site_row.sh --banks`) and es2
(`site_row.sh`), suite es1 (banks) / es2, field_light es1–2 (`site_row.sh`), field_hard es2 (`gate_row.sh`; es1 is the
neutrality edit1 row). Stage B: `_flat` twins of the 7 candidates es1–2 (`site_row.sh`, no banks), suite / field_light
/ field_hard `_flat` es1–2 (`gate_row.sh`).

CPU products (campaign dir): `results/stop0/stop0_read.json` (the STOP-0 read), `results/stop0/thresholds_draft.json`
(the draft it read), `thresholds_site_v1.json` (frozen), `results/probes/SITE6_tstar.site_{trench,ledge_down}__omni.es1.json`
(T*'s gate-d reference, IG report), `results/replay/replay_site_tstar_es1.json` (pilot task-term replay),
`results/stop0/review{1,2}_findings.md` (the two independent reviews).

## Step 7 — pilot + STOP-1 rows (2026-10-29 03:14 → 05:00, ≈ 1.8 GPU-h)

| Queue run (`scripts/queue_step7.sh`) | Log | Result |
|---|---|---|
| P.check, P.train (03:14–04:28) | `logs/queue_step7.log`, `logs/P.train.gate.log` | `SITE7_pilot` model_27991.pt (resume T* 25992, 2000 its, 2.148 s/it, 0 NaN) |
| 12 rows + probes + read (04:28–05:00) | `logs/queue_step7.log` | all rc 0; `QUEUE_STEP7_DONE fail=0` |

Run dir: `<worktree>/parkour/logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot`. Rows:
`rows/lr/SITE7_pilot/<scenario>/seed00k/<stamp>` (trench / ledge_down es1 banks + es2, their `_flat` twins es1–2,
field_hard es1–2, blockers es1 banks, suite es1 banks). Probes: `results/probes/SITE7_pilot.site_{trench,ledge_down}__omni.es1.json`.
STOP-1 read: `results/stop1/stop1_read.json`. CPU diagnosis: `results/stop1/diag/`.

## Step 8 prep — preflight (2026-10-29 05:03 →)

`pipeline.py run --spec chain/preflight/pipeline_preflight.yaml --run PF` (50 its per stage; ~0.7 GPU-h).
Queue log: `chain/preflight/PF/pipeline_queue.log`.
Try 1 (05:01–06:05, ≈ 1.05 GPU-h): driver without PYTHONPATH → mixed tree; s1 eval hung 3600 s; stopped
(`chain/preflight/PF.try1_mixedtree`). Launcher fixed (792c45fa). Try 2 (06:08–06:45, ≈ 0.62 GPU-h): PASS; queue PARKED
with FAIL halts only; heads under `<worktree>/parkour/logs/rsl_rl/crab_hex_omni_{flat_walk,teacher}/2026-10-29_06-*_seed19_X0{1..4}_*`.

## PLAN_rev1 R2 / R3 — code move + CPU acceptance (2026-10-29, ≈ 0.1 GPU-h)

R2 (code move, CPU only): R2 workflow report in the session; decisions in CHARTER "R2 done; review; four decisions".
R3 (CPU acceptance C1–C7, binding): records under `results/r3/` (`c1_tests.md`, `c2_dumps.md` + `c2_dumps/compare.json`,
`c3_c7.md`, `R3_AUDIT.md`). C2 started Kit 21 times for config dumps only (`scripts/c2_dump.py` via `isaac_gate.sh` /
`kit_run.sh`, ≈ 10–15 s each, no physics); the pre-move tree was a `git archive HEAD` export in the session scratchpad.
Re-frozen `pilot2_lines.json` sha256 `5762766f…`; `results/replan/v_calibration.json` (V on T*, 1.000 / 1.000).
R3b (CPU): spec edit + re-lock at code_sha 794c4816; `chain/offline_checks.sh` fail=0; records `results/r3b/`;
`results/stop1b/acceptance.json`. PF2's generated files: `chain/preflight/PF2/` (41, locked).

## PLAN_rev1 R6 / R7 — pre-checks, spec delta, step-9 shallow gate, early watcher (2026-10-30, ≈ 0.44 GPU-h)

R6 pre-check rows: `scripts/queue_r6_checks.sh` (01:58–02:24, six rows rc 0); read `results/stop1b/r6_precheck_read.json`.
R7 (CPU): M1 '9' → '3' in `chain/pipeline_site.yaml`, chain re-locked (`2bf81c47…`), preflight lock unchanged; step-9
shallow gate `thresholds_site_v1_2.json` + `scripts/readout_v1_2.py`; `scripts/early_watch.py`; records `results/r7/`.
Step 8 seed A launched after this commit; watcher logs `results/step8/early_watch_{3000,6000}.log`.
Launched 2026-10-30 13:57:07: queue pid 1566890 (`pipeline.py run --spec chain/pipeline_site.yaml --run A`, unit cands-A-1793383027, s1 seed 19); early watchers (`scripts/launch_early_watch.sh A 3000 6000`) both "frozen OK"; sentinel waits via `scripts/wait_sentinel.sh`.
- s1 gate PASS 16:34 (`chain/A/gates/s1.json`, v1.2): survival 1.00 fwd/side/back, ratio 0.99 / 0.90 / 0.99, side22 FAST/FAST; head `model_5999.pt` (3b3ebe00…). s1 wall time 2.6 h incl. rows. c4 launched 16:34 (unit cands-A-1793392462).
- c4 gate PASS 17:24 (`chain/A/gates/c4.json`): survival 0.96 / 1.00 / 0.97 fwd/side/back (F19 c4 1.00 all), ratio 0.97 / 0.94 / 0.95, side22 FAST/FAST; move_turn survival 0.00 as F19 c4 (untrained there); turn facing_closed 0.150 (F19 0.027). Head `model_7498.pt`. c5 launched 17:24 (unit cands-A-1793395491).
- c5 gate PASS 18:15 (`chain/A/gates/c5.json`): survival 0.98 / 1.00 / 0.94 / 1.00 fwd/side/back/diag (F19 c5 1.00 / 1.00 / 0.99 / 1.00), ratio 0.95 / 0.98 / 0.90 / 0.89, side22 FAST/FAST; head `model_8997.pt`. WATCH: move_turn survival 0.45 vs F19 c5 0.885 (report-only here; F19 itself read 0.495 at c6, 0.515 at c6x, 1.00 at p2a; first decisive move_turn line is p3a stable90 >= 0.885). c6 launched 18:15 (unit cands-A-1793398514).
- c6 gate PASS 19:21 (`chain/A/gates/c6.json`): survival 0.93 / 1.00 / 0.97 / 1.00 fwd/side/back/diag (F19 c6 1.00 all), ratio 0.85 / 0.97 / 0.80 / 0.86 (F19 0.90 / 0.99 / 0.92 / 0.93), side22 FAST/FAST; turn_band facing_closed turn 0.74 / turn_mid 0.84 (F19 0.75 / 0.65); head `model_10996.pt`. move_turn survival 0.965 (F19 c6 0.495) -> c5 watch cleared. NEW WATCH: translate ratios below F19 (back -0.12, diag -0.07, fwd -0.05; fwd survival 0.93) -- relevant to step-9 gate a suite track_err vs T*; re-read at c6x and p2a. c6x launched 19:21 (unit cands-A-1793402514).
- c6x gate PASS 21:33 (`chain/A/gates/c6x.json`): survival 1.00 all four, ratio 1.01 / 1.05 / 0.99 / 0.98 fwd/side/back/diag (F19 0.99 / 1.03 / 0.98 / 0.97) -> c6 tracking watch cleared; move_turn survival 0.935 (F19 0.515), turn facing_closed 0.80 (F19 0.44); head `model_14995.pt`. Field rows (report-only, n 100 each, es1/es2): field_hard 0.45 / 0.55 (F19 0.60 / 0.49; pooled -0.045), field_light 0.89 / 0.85 (F19 0.95 / 0.98; pooled -0.095), ring_obst 0.91 / 0.90 (F19 0.93 / 0.96). WATCH: field_light below F19 entering p2a (step-9 gate a row; p2a trains the field). p2a (site stage) launched 21:33 (unit cands-A-1793410413); early watchers saw the stage start.
- p2a (site stage) LIVE 21:35 (`crab_hex_omni_teacher/2026-10-30_21-33-45_seed19_X06_p2a_A15pB`, from c6x `model_15000.pt`); env.yaml has the site kinds (B4 rung) + friction combine multiply. Both early watchers picked up the run dir at 21:36 (n_its 67, ≈ 2.2 s/it → 3000 read ≈ 23:25, 6000 ≈ 01:15).
- p2a early read at site it 3000 (23:35, `results/step8/early_3000.json` 9cb806ac…, frozen file 3eef9e30 OK, tool 0df740ce OK): verdict **RECORD_NOTIFY**, stage keeps running. NS line (binding, decision 4) NOT_FIRED: trench last-mean 0.105 m vs null 0.078 m (above), ledge_down 0.049 m vs null 0.057 m (at/below); FIRE needs both. B5 crab_failure_flat 0.189 (its 2700–3000) < 0.34 -> continue. Stall monitor fires on both primaries (rule: trench at rel it 1900, level 1.45, up share 0.40; ledge_down at 1500, level 0.76, up share 0.375) -> PLAN_rev1 step-8 event row "record, notify; the stage continues; you may kill". Report lines: STOP 1b T1 metres line missed (trench 0.105 / 0.198, ledge_down 0.049 / 0.148; pilot-2 at 2000 its read 0.075 / 0.063); M met on trench (up 22 / down 20), missed on ledge_down (17 / 26). Also low and flat in levels: pits 0.51, straddle 0.28, terraces 0.81, snags 1.26, rubble 1.64, ledge_up 1.77, ramps 2.13; field kinds 4.5–4.8, flat 5.7, chests 4.26. Blockers: T3 MET (crash share falls early -> late, -0.067, SE 0.035), T4 MET (pointing-at-blocker blocked share 0.998 >= 0.80); crash given blocked 0.22–0.25. Hold shares stand / move / turn / move_turn 0.13 / 0.46 / 0.08 / 0.17. GPU ≈ 22.0 / 60 h.
- p2a early read at site it 6000 (01:32, `results/step8/early_6000.json` 5ed4c637…, frozen file + tool OK; report-only for NS by the frozen `read_its`): verdict **RECORD_NOTIFY**, stage keeps running; no user answer to the 3000 keep / kill question, so the pre-registered default (continue) stands. NS NOT_FIRED with both primaries now above their nulls: trench 0.110 m vs 0.078 m (3000: 0.105), ledge_down 0.062 m vs 0.0575 m (3000: 0.049). B5 0.170 (its 5700–6000) < 0.34. Stall monitor still fires on trench and ledge_down (ledge_down cond true at 6000, slope −0.0011; trench cond false at 6000, slope +0.0010). Levels 3000 -> 6000: trench 1.45 -> 1.54, ledge_down 0.76 -> 1.08, pits 0.51 -> 0.49, straddle 0.28 -> 0.58, terraces 0.81 -> 1.07, snags 1.26 -> 1.44, rubble 1.64 -> 1.67, ledge_up 1.77 -> 1.57, ramps 2.13 -> 3.87; field_dense 4.46 -> 5.61, field_sparse 4.75 -> 6.04, flat 5.70 -> 5.98, chests 4.26 -> 4.27, walls 4.89. T1 metres line (report) still missed (0.110 / 0.198, 0.062 / 0.148); M met on both. Blockers: T3 now BAND (+0.010, SE 0.024; crash trend flat, was falling at 3000), T4 MET 0.998; crash given blocked last 500 its chests 0.19 (3000: 0.25), walls 0.27 (3000: 0.24). Hold shares 0.13 / 0.47 / 0.09 / 0.15. Site gate (8000) ≈ 02:50 + rows. GPU ≈ 23.9 / 60 h.
- p2a (site stage) gate PASS 05:12 (`chain/A/gates/p2a.json`, v1.2; no halt lines, no watch flags): capability field_hard 0.725 pooled es1–4 (0.71 / 0.77 / 0.68 / 0.74) vs line 0.635 (F19 p2a 0.772, −0.05); survival 1.00 all four translates es1–2; ratio fwd / side / back / diag 0.97 / 1.14 / 1.01 / 1.02 es1 (F19 1.05 / 1.06 / 1.06 / 1.00); side22 FAST/FAST (median 0.251 / 0.253 s, F19 0.236 / 0.234); live_collapse 0. Report rows: field_light 0.98 / 0.98 (F19 0.99 / 0.99) -> c6x field_light watch CLEARED; ring_obst 1.00 / 1.00; field_turn 0.97 / 0.97; move_turn ratio 0.79 (F19 0.79), facing_closed 0.73 (F19 0.59); turn facing_closed 0.96 (F19 0.94); tripod 0.67–0.78 (F19 0.60–0.82). NEW WATCH: side ratio 1.14 overshoot (|r−1| 0.14 vs F19 p2a 0.065) — step-9 gate a suite track_err vs T*; re-read at p3a / p3b. Head `model_22994.pt` (c375513e…). Site stage wall time 7.6 h incl. rows (21:33 -> 05:12). p3a launched 05:12 (unit cands-A-1793437928). GPU ≈ 27.6 / 60 h.
- p3a LIVE 05:14 (`crab_hex_omni_teacher/2026-10-31_05-12-20_seed19_X07_p3a_A15pB`, from site head, first save `model_23000.pt`); env.yaml: site kinds B4, friction combine multiply, payload_reset kg 0–90 / zero_frac 0.25 / com_xy 0.10 / com_z 0.309, max_init_terrain_level 3 (R7 M1 cap) — matches the spec. Expected gate ≈ 07:30 + rows.
- **p3a gate HALT 09:05** (`chain/A/gates/p3a.json`, `chain/A/halts/p3a.1.json`, class FAIL, chain PARKED — `pipeline.py continue` decides; options accept-chance / amend / abort): (1) `p3a.capability.stable_at_90` = 45 vs 90 — levels 0 and 45 stable, level 90 fails only `p3a.stable90.survival.move_turn.es2` (line 0.885); (2) `p3a.capability.zero_kg_paired` max margin use 1.80 vs ≤ 1.0 against the run's own p2a (F19 p3a 2.71 and R18 p3a 1.66 also halted here; both accepted as chance by the user, disclosed; neither failed stable_at_90). Head `model_25993.pt`. p3a wall time 3.9 h incl. rows (05:12 -> 09:05). GPU idle while parked; ≈ 31.5 / 60 h. Diagnosis workflow `wf_87be7398-943` running (opus + independent fable re-derivation, telemetry, options, synthesis) before the user decision.
- Diagnosis `wf_87be7398-943` done (5 agents; both re-derivations reproduce the gate exactly; `results/step8/p3a_halt_diagnosis.json`): real right-hand move_turn loss under load + R18/F19-class 0-kg drift; CHARTER entry 50a139ba. **User decision (CHARTER 303f64de): accept and disclose (not chance), run p3b; step 9 runs even if p3b misses 135 kg with a 0-kg PASS.** `pipeline.py continue --run A --accept-chance p3a` 09:56 -> halt p3a.1 status accepted; queue pid 1731334; p3b launched 09:56 (unit cands-A-1793454974).
- p3b LIVE 09:58 (`crab_hex_omni_teacher/2026-10-31_09-56-26_seed19_X08_p3b_A15pB`, from p3a `model_25993.pt`, first save `model_26000.pt`); env.yaml: site kinds B4, friction combine multiply, payload_reset kg 0–180 / zero_frac 0.25 / com_xy 0.10 / com_z 0.309, max_init_terrain_level 3 — matches the spec. Training ends ≈ 11:55; gate after the level rows (0–180 kg) ≈ 14:00–14:30.
- **p3b gate CEILING 14:32** (`chain/A/gates/p3b.json`, v1.2; ceiling stages never HALT): max_stable **135** (levels 0 / 45 / 90 / 135 stable; 180 fails only `p3a.stable90.field_light_completion`) -> gate a payload line (>= 135) met. **Paired 0-kg check FAIL** (use 2.08 vs <= 1.0, against the run's own p2a): `track_err back` worse by 0.118 / 0.128 > R 0.0617 (es1 / es2) — back ratio **1.130 / 1.132** (overshoot; p2a 1.01 / 1.00, p3a 1.05 / 1.05, T* 0.99 / 0.99). WATCH: side ratio 1.14 -> 1.04 (an |r − 1| improvement). fwd 0.97 -> 1.06 (within margin), move_turn ratio 0.728 / 0.734 (within margin; p3a 0.715 / 0.732). Report rows: field_hard 0.82 / 0.92, field_light 0.99 / 0.98, ring_obst 1.00 / 1.00, field_turn 1.00 / 0.99, side22 FAST/FAST, survival 1.00 everywhere at 0 kg. Head `model_28992.pt` (26bef775…). Pipeline END: the tstar selection chose p3a (max_stable 45, accepted) and excluded p3b (0-kg FAIL). p3b wall 4.6 h incl. rows (09:56 -> 14:32); GPU ≈ 36.1 / 60 h. **CHARTER precondition fired** (p3b 0-kg PASS before step 9: stop and ask). Diagnosis workflow `wf_47169094-fd0` running (opus + independent fable re-derivation with a step-9 gate-a projection, telemetry, options, synthesis).
- Diagnosis `wf_47169094-fd0` done (5 agents; both re-derivations reproduce the gate exactly; `results/step8/p3b_zero_kg_diagnosis.json`): a load-independent back speed overshoot (1.13 × at every kg, ≈ 0.249 m/s ≈ training back semi-axis), not a capability loss; unprecedented in F19 / R18 / site A. Step-9 gate a projects a suite back FAIL vs T* (use ≈ 1.9–2.0), so seed A cannot become the head and seed B cannot launch. CHARTER entry written; awaiting the user decision (recommend: override the precondition and run step 9 on p3b, with es3–4 only if b and c pass at es1–2).
- **User decision 3 (CHARTER): override the step-9 precondition, run step 9 as pre-registered on p3b `model_28992`;** es3–4 run only if b and c both pass at es1–2 (rule fixed before any step-9 number). Step-9 prep (fill copy, queue, rows) next.
- Step-9 launch prepared 16:15 (design `wf_b989f5e8-bbd`, independent fable review READY): fill `thresholds_site_v1_2_fill9.json` 0c983169… (STEP9_FILL OK; diff = names.tstar → SITE9_tstar, payload stage_read → chain/A/gates/p3b.json), env `envs/site9_new.site_eval.env` c515782b…, `_sitedr` manifest 0fdd8b4e…, `scripts/queue_step9.sh` (canary first, build_check, DDC line 110), `scripts/build_check.py` (OK), `step9_envs.py` / `make_step9_fill.py`. Relaunch rule and launchers pre-registered (CHARTER). Dry run fail=0: 78 rows ≈ 4.5–5.7 GPU-h.
