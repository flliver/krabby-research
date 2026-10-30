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
