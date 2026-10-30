# R7 CPU deliverables: independent check (2026-10-30)

Scope: the three CPU deliverables that gate the step-8 launch (R7 spec delta + re-lock, the step-9 shallow-row gate,
the step-8 early-read watcher), checked against CHARTER 2026-10-30 ("STOP 1b decisions", "Pre-check rows",
"Trench-rung decision"), PLAN "Gates" / decision rules / step 9 and PLAN_rev1 R7 / "Step 8 changes", and by running
the tools. CPU only (`CUDA_VISIBLE_DEVICES=""`), 0 GPU-h, no Kit, no `pipeline.py run` / `continue`, no git writes.
Nothing in the campaign was edited except this file; `chain/preflight/` untouched. Scratch:
`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/`
(`chk_r7_mutation.py`, `chk_hashes.py`, `chk_r7_spec_m1_9.yaml`, `probe_early_3000.json` + its lock).

## Verdict: FAIL to launch as the tree stands -- one blocking defect

**B1 (blocking). The frozen step-8 early line no longer validates, so the watcher refuses and the binding
site-it-3000 read would return INCOMPLETE.** The shallow-gate deliverable edited `scripts/readout.py`
(sha256 `d9d1ee7e…` at HEAD and in `step8_early_lines.json` -> `0ba24de1…` in the tree). That file is a pinned
dependency of the frozen line (`early_read.dep_files()`), so today:
- `early_read.py --check-frozen` -> rc 1, `['readout.py: sha256 0ba24de182f3 != frozen d9d1ee7e1791']`;
- `early_watch.py --run A --spec chain/pipeline_site.yaml --read-it 3000` -> `EARLY_READ it=3000 verdict=REFUSED
  why=frozen_file:…`, rc 2 (probe with `--out` in the scratchpad);
- `early_read.py --run <dir> --read-it 3000` would set `overall.action` INCOMPLETE (`early_read()` does so whenever
  `load_frozen()` reports a problem) -- the decision-4 stop-and-ask could not fire;
- `tests/unit/test_site_teacher_tools.py`: 94 passed, **1 failed** (`test_early_line_frozen_file`).

Both deliverables reported this themselves; neither could fix it (the frozen file was off limits). It is a real
conflict between two accepted deliverables, not a tooling artefact: the shallow gate needs the readout edit, the
early line needs readout's frozen bytes. The numbers are unaffected (the dry run below reproduces the pilot-2
validation read bit for bit, and the shallow deliverable re-ran `--validate` with identical output), so the fix is
a bookkeeping decision main must record before launch: (a) move the shallow-gate code out of `readout.py` into its
own module and restore readout's frozen bytes, or (b) a recorded re-freeze of `step8_early_lines.json` (new sha in
`early_watch.FROZEN_SHA256`), then re-run `--check-frozen`, the watcher refusal probe and the unit tests. Until one
of these is done the "early read" launch precondition (PLAN_rev1 Step 8: "frozen before step 8 launches") is not met.

Everything else below checks out.

## 1. R7 spec delta and re-lock (`r7_spec`) -- OK

- `git diff -U0 chain/A` is exactly the 9 lines claimed: `candidates.yaml` p3a / p3b chains `'9' -> '3'`,
  `envs/p3{a,b}.{train,distill}.env` `=9 -> =3`, `plan.json` spec_sha256 + p3a / p3b overlay_sha256. No eval or row
  env changed. `git diff --stat chain/preflight` is empty (PF and PF2 records intact).
- Spec: `payload.training.KRABBY_MAX_INIT_TERRAIN_LEVEL: '3'`, `live.collapse` untouched (matches CHARTER "lower M1's
  cap to 3", `after` 300 kept, as r7_m1.md decided). Prose and the pin_blockers R7 item updated.
- Offline steps re-run one by one (the script's own commands): `make_preflight --check` byte-identical; `gen --check`
  A and PF2 byte-identical; `check --run A` and `check --run PF2` "check: clean" (lock pin guard incl.);
  `spec_audit.py --row-dry` -> `SPEC_AUDIT PASS (281 lines, 0 failing)`, including the new lines "p3a/p3b M1 parses
  to 3", "R7: PF2_RAN = {M1: '9'}; chain '3', preflight '9'", "preflight payload = chain's except M1 '9'",
  "PF2 envs = chain A's except the M1 line of p3a train/distill", "only p3a's train/distill differ".
- `pipeline.preflight(Spec(chain), 'A') == []` and `pipeline.preflight(Spec(preflight), 'PF2') == []`.
- Mutation (scratch copy of the spec with M1 back to `'9'`, nothing in the repo touched): spec_audit FAILs the
  payload line (`{'KRABBY_MAX_INIT_TERRAIN_LEVEL': ('3', '9')}`) and the R7 line (`{'chain': '9', 'preflight':
  '9'}`), so a '9' cannot pass. (The scratch copy also trips path-relative checks; those are artefacts of the copy's
  location, not of the mutation.) `PF2_RAN` dropped in memory: 2 FAIL (derivation byte-identity and the R7 line).
- PF2 record: pinning the preflight spec's M1 at the 9 PF2 ran (`make_preflight.PF2_RAN`) keeps the preflight spec
  (`cceac95b…`), PF2's generated files and the preflight lock (`3cab2b93…`, 123 files) byte-identical to the
  committed record, and spec_audit declares that single difference. PLAN_rev1 R7 says PF2 is not re-run for a spec
  value. Justified; the cost (M1 = 3 not smoked) is stated and is the same parse / draw path with a smaller cap.
- Locks: chain lock `2bf81c47…` (157 files, none missing, code_sha `525161a7…`, eval_sha `4f04a278…`, tools_sha
  `909d400c…`, dirty []). The lock records git HEAD 557efc92 while the re-locked files are uncommitted: commit
  before the step-8 pin (open question 1 of the deliverable; not a defect of the lock).

## 2. Step-9 shallow-row gate (`shallow_gate`) -- OK, modulo B1

- `thresholds_site_v1_2.json` (`5ff06a2a…`) vs v1.1 (`dcb068d5…`, unchanged) key by key (my own leaf walk, 411 v1.1
  leaves): outside the `provenance` block the only change is the added `gate_a.shallow_rows`; vs v1 (`98f2ea0a…`,
  unchanged) the only changes are `gate_e.abs_line 0.1 -> null` (v1.1's) plus that block.
  `make_thresholds_v1_2.py --check` -> `V1_2 OK diff [["added", ["gate_a","shallow_rows"]]]`; v1.1's `--check` still OK.
- The block matches the CHARTER decision: rows `site_trench_d00_03__omni` and `site_ledge_down_d00_03__omni` at es
  [1, 2], completion, `new >= T* - max(0.05, 2 SE)`, both teachers, lowband manifest, es1 `site_row.sh --banks` /
  es2 `site_row.sh` (the pre-check rows' launchers), `replication: false`.
- `readout.gate_a` adds `a.shallow.<row>` per row via `gate_a_shallow`: `compare(ctx, who, "tstar", [sc], [1, 2],
  fn=eps)` pools es1-2 paired on (scenario, es, env_index), SE from `paired_completion_se`, PASS iff
  `new >= T* - max(floor, se_mult*SE)`; INCOMPLETE on a missing row, INVALID on a pairing / build problem or a row
  not run under the declared launcher / rec_args / manifest. Gate a's `status` includes the lines (`status_of`:
  INVALID > INCOMPLETE > FAIL > PASS) and `fail_lines` names them; `gates_mode es12` adds `decision_inputs`, so
  PLAN's "b and c, but a fails -> HALT" row fires on a shallow regression for seed A. Seed B
  (`replication_mode`) reads `replication_lines(th)` = (field_hard, suite) only, as PLAN "replication" says.
- Required rows: `shallow_row_slots` expands to 8 slots (2 rows x es1-2 x {new, T*}); the completeness check lists
  the ones not OK. T* still needs only ledge_down es2 (SITE9_tstar has the other three at this build).
- Synthetic cases (unit tests, read and run): -0.20 FAIL / identical PASS; floor binding -0.04 PASS, -0.06 FAIL; SE
  binding -0.08 PASS; missing T* row INCOMPLETE (never PASS); both arms wrong launcher INVALID; wrong manifest
  INVALID; unlike arms INVALID; gates_mode a = FAIL with the two shallow ids; seed B has no shallow line.
- Real rows: pilot-2 vs SITE9_tstar trench es1-2 = 0.64 vs 0.80, diff -0.160, SE 0.0305, margin 0.061, FAIL --
  equals the CHARTER "Pre-check rows" pooled line (0.64 vs 0.80, -0.16, SE 0.031). ledge_down INCOMPLETE (es2 not
  run for either arm, correct).
- Non-blocking notes: `names.tstar` is still `SITE6_tstar` (the pre-registered step-9 switch to SITE9_tstar via
  `make_thresholds.TSTAR_RERUN` must be applied for the line to read); `scripts/gate_e_v1_1_read.py:69,76` labels
  `RO.THRESHOLDS` (now v1.2) as "v1_1" -- its record is already written and gate e is identical in v1.2, but a
  re-run would mislabel the path (one-token fix `RO.THRESHOLDS_V1_1`).

## 3. Step-8 early-read watcher (`early_watch`) -- OK, blocked by B1

- `tests/unit/test_site_teacher_early_watch.py`: 21 passed (0.6 s).
- `early_watch.py --dry-run` re-run here: synthetic queue log, p2a LIVE line arriving after two polls, first step
  25992, n_its 2000 (lagging tag used), full re-read agreed, read 17.3 s rc 0, `EARLY_READ_DRY it=2000
  verdict=STOP_AND_ASK … parity=PASS frozen=MISMATCH` -- parity against `early_line_validation.json` reads.pilot2 is
  exact (verdict FIRE, action STOP_AND_ASK, per-kind W / T / line / f / s / status).
- Stage: `STAGE = "p2a"` literal; `queue_state` takes the run dir only from `LIVE stage=p2a run_dir=…` (last of the
  current attempt), ignores s1 / c6x LIVE lines (the dry run's c6x LIVE with a nonexistent dir was ignored), ends on
  `GATE` / `HALT stage=p2a` or a later `STAGE`, and on `PARKED` / `END` / `STOPPED` (cleared by `START`). The
  sentinel formats match `tp_lib.sentinel` + `Ctx.say` (`T4PIPE <KIND> run=A …`) and the emitters in pipeline.py
  (LIVE at 1218 with an absolute `run_dir` from `L.LOG_ROOT / exp`; STAGE 1880; GATE 1894; HALT 1317; PARKED 1851;
  END 1855 / 1817; START 1826; STOPPED 1843 / 1862). The queue-log path `spec dir / runs[A].dir / pipeline_queue.log`
  equals `Ctx.qlog` (`spec.run_dir(run) / "pipeline_queue.log"`).
- Iterations are relative to the stage start: `n_its = last - first + 1` with `first = early_read.first_step` (min
  step over `site_*` in the p2a run dir, which is a new run dir per driver window) and `last` the lagging
  `site_metres/{trench,ledge_down}` step; the read at `n_its >= N + 10` live or `>= N` after an end, then a full
  re-read confirms; early_read truncates to relative its < N itself. tensorboard's reservoir keeps the latest sample
  (`always_keep_last=True`), so the size-1 incremental reader's `last` is exact (the dry run agrees with the full read).
- Frozen sha: checked at start and again at read time (file sha `3eef9e30…`, tool sha `0df740ce…`, tool path, N in
  `read_its`, `--check-frozen` rc 0); a live mismatch REFUSES rc 2 (probe above). NOT_REACHED exits 0 after one grace
  poll on a stage / run end, or after `--max-wait-h` (unit-tested). No pgrep / kill / signal / pipeline.py / Kit.
- 6000 mapping (deliverable's open question 2): an NS-only STOP_AND_ASK is written REPORT at 6000 (frozen `read_its`
  says report-only) while B5 keeps STOP_AND_ASK (PLAN_rev1 Step 8). Consistent with both documents; the raw action
  is kept in the watch record. Not a defect; main may want to record the reading in CHARTER.

## 4. Invariants at the end

- `run_candidates.code_sha()` = `525161a72c9b749f603873bd74a978ec240f13b977d3a30c5f5245a5f650b7cf`,
  `eval_sha()` = `4f04a278f439078dbf6a6fe8abe67dbbecce1e841d552ff5300f588dfad220c5`, `dirty_paths()` = [] (unchanged).
- `thresholds_site_v1.json` `98f2ea0a…`, `thresholds_site_v1_1.json` `dcb068d5…`, `pilot2_lines.json` `5762766f…`,
  `step8_early_lines.json` `3eef9e30…`, `early_read.py` `0df740ce…`: unchanged. `readout.py` `0ba24de1…` (B1).
- `tests/unit/test_site_teacher_tools.py`: 94 passed, 1 failed (B1). `test_site_teacher_early_watch.py`: 21 passed.
- `git status` after this check shows the same modified / untracked set as before it (plus this file); the dry run
  rewrote only its own files under `results/r7/early_watch_dry/`.

## Fix round (2026-10-30): B1 fixed by option (a)

readout.py restored to its frozen bytes (`d9d1ee7e…`); the shallow gate moved to `scripts/readout_v1_2.py` (the
step-9 gates entry point; details and proof in `shallow_gate.md` / `early_watch.md` "Fix round"). Re-run here:
`early_read.py --check-frozen` rc 0; watcher live probe `frozen OK` -> NOT_REACHED (no longer REFUSED); dry run
`parity=PASS frozen=OK`; both unit-test files 117 passed / 0 failed; offline-check steps all rc 0 (SPEC_AUDIT PASS,
281 lines, 0 failing); `preflight(A)` and `preflight(PF2)` []; code_sha / eval_sha / both locks / the four pinned
files unchanged. No spec change, so no re-lock.
