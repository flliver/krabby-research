# Step-9 shallow-row gate (thresholds v1.2)

2026-10-30. Source: the CHARTER 2026-10-30 entry "Trench-rung decision; CPU deliverables done", user decision "Gate the
shallow rows at step 9". This was CPU-only work (`CUDA_VISIBLE_DEVICES=""`): 0 GPU-h, no Kit, no `pipeline.py run` or
`continue`, no git writes. No product code changed: `code_sha` 525161a7… and `eval_sha` 4f04a278… are the same before
and after (`run_candidates.code_sha()` / `eval_sha()`).

**One blocking side effect (§6).** `readout.py` is a pinned dependency of the frozen `step8_early_lines.json`. Editing
it means the binding site-iteration-3000 read reports INCOMPLETE until that file is re-frozen. I was not allowed to
re-freeze it, so the decision is left for whoever owns that file.

## 1. The line

The line is in gate a. It covers each of `site_trench_d00_03__omni` and `site_ledge_down_d00_03__omni` (from
`manifests/scenarios_site_lowband.yaml`). For each row, pooled over env seeds 1–2 and paired on
(scenario, es, env_index) through `readout.paired` and `thresholds.paired_completion_se`:

    new completion >= T* completion - max(0.05, 2 x SE_diff)

- **Launcher rule.** The row must be read under the like-for-like launcher rule: es1 `site_row.sh --banks`, es2
  `site_row.sh`, for both teachers.
- **What `readout.gate_a_shallow` checks, in order:**
  1. Every row is OK (`row()` checks). If one is not, the line is INCOMPLETE.
  2. The pairing is valid. Both arms have one build and identical layers and spawns, and the two arms agree on
     `tp_row` `by` and `rec_args` (`pairing_problems`). If not, the line is INVALID.
  3. Every row ran under the declared launcher and recorder arguments for its env seed, from the declared manifest
     (`shallow_launcher_problems`). If not, the line is INVALID.
  4. The line itself.
- **Strictness.** Step 3 is stricter than the other site rows, which require only that the two arms are alike. It pins
  the rule as decided, so both arms skipping `--banks` at es1 cannot pass silently.

## 2. `thresholds_site_v1_2.json` (built, not typed)

`scripts/make_thresholds_v1_2.py` builds the file from v1.1. It refuses to build unless v1 and v1.1 have their pinned
sha256 values, and it refuses to overwrite an existing v1.2.

| | v1.1 | v1.2 |
|---|---|---|
| sha256 | `dcb068d558f5f4f22fcd17841fa86b662e96b15a96cbb6f60b3edd228e2dd95b` (unchanged, byte for byte) | `5ff06a2aad8fb2de1468b2430c0057f15d515cee261e32745c16044ccfb5cb3d` |
| `gate_a.shallow_rows` | absent | the new block (below) |
| every other key, including `version` / `frozen_at` | — | v1.1's values |
| `provenance` | v1.1's | v1.2's (CHARTER entry, decision text, v1.1 path / sha / version, the diff, the builder); v1.1's block kept verbatim under `provenance.previous` |

v1 is also unchanged (`98f2ea0a…f612`).

The new block:

```json
"shallow_rows": {"rows": {"site_trench_d00_03__omni": [1, 2], "site_ledge_down_d00_03__omni": [1, 2]},
  "statistic": "completion", "floor": 0.05, "se_mult": 2.0,
  "pooling": "per row, pooled over its env seeds, paired on (env seed, env_index)",
  "teachers": ["new", "tstar"], "manifest": "scenarios_site_lowband.yaml",
  "launcher": {"1": {"by": "site_row.sh", "rec_args": ["--banks"]}, "2": {"by": "site_row.sh", "rec_args": []}},
  "replication": false, "replication_note": "...", "source": "CHARTER.md 2026-10-30 'Trench-rung decision' ..."}
```

**Key-by-key proof.** `make_thresholds_v1_2.py --check` exits 0 and prints `V1_2 OK`. The record is
`thresholds_v1_1_v1_2_diff.json` in this directory. The check walks all 411 leaves of v1.1, with dicts compared by key,
lists element by element and types strictly, and sets `provenance` aside. It proves:
- The diff v1.1 → v1.2 is exactly `[("added", ["gate_a", "shallow_rows"])]`.
- The diff v1 → v1.2 is exactly v1.1's own change (`gate_e.abs_line` 0.1 → null) plus this block.
- v1.2 equals `build(v1.1)` byte for byte.
- `provenance.diff_v1_1_to_v1_2` matches the computed diff, `derived_from.sha256` is v1.1's, and `previous` is v1.1's
  provenance.
- Top-level key order is v1.1's, and `gate_a`'s keys are v1.1's with `shallow_rows` last.

`make_thresholds_v1_1.py --check` still prints `V1_1 OK`.

## 3. `readout.py`

- **Default file.** `THRESHOLDS` is now `thresholds_site_v1_2.json`. The new `THRESHOLDS_V1_1` names v1.1, and
  `THRESHOLDS_V1` names v1. Either can still be passed with `--thresholds`. Neither has `shallow_rows`, so gate a then
  has no shallow line, and every other gate-a value they read is unchanged.
- **`gate_a`.** When `gate_a.shallow_rows` is present it adds lines `a.shallow.<row>` after the suite lines, and only
  when `only` is None or contains `"shallow"`. `ess_override` (seed B's field_hard es1–2) does not touch them. Gate a's
  status is `status_of` over every line, so the shallow lines count toward it. A new `fail_lines` field lists the ids of
  the FAIL lines.
- **Each line records:** new / T* / diff / SE / n / margin / line, `per_es` (es1, es2) and its four `slots`.
- **The decision table "a fails".** No code implements PLAN's step-9 decision table: `gates_mode` reports the gate
  statuses. So "a fails" is gate a's status, and that status now includes the shallow lines. To make this explicit,
  `gates_mode es12` adds `decision_inputs` (printed by the CLI) with:
  - `a_status`;
  - `a_fail_lines`;
  - `a_fails_includes_shallow`;
  - `shallow_rows_required`, the 8 slots;
  - `shallow_rows_not_ok`, which is the completeness check.

  The PLAN row "b ∧ c, but a fails → HALT; the user decides" therefore fires on a shallow regression.
- **Precedence.** `status_of` is unchanged: INVALID > INCOMPLETE > FAIL > PASS. A missing shallow row makes gate a
  INCOMPLETE, never PASS.
- **`replication_mode` (seed B).** It reads `only=replication_lines(th)`, which is `("field_hard__omni", "suite")`.
  `"shallow"` is added only if the block says `replication: true`, and v1.2 says false. Gates b, c and e are unchanged.
- **Template.** `thresholds_template()` (`--template`) is the v1 skeleton and is unchanged, as it was for v1.1. Only the
  docstring shows the optional `shallow_rows` block.

## 4. Step-9 rows and seed B

- **No step-9 queue or row list exists yet.** I checked the chain spec (`step9_handoff`, `seed_b.rows_note`), the
  `scripts/queue_*.sh` files, `make_thresholds.py` and readout.
- **Where the rows are now recorded.** The thresholds file's `gate_a.shallow_rows` block (`rows`, `teachers`,
  `launcher`, `manifest`) is the row list. `readout.shallow_row_slots(th)` expands it into the slots the future step-9
  queue must run: 2 rows × es1–2 × {new, T*} = 8, with es1 using `site_row.sh --banks` and es2 using `site_row.sh`, both
  from `scenarios_site_lowband.yaml`.
- **Completeness check.** The read-out's check is the line's own INCOMPLETE plus `decision_inputs.shallow_rows_not_ok`.
- **Rows the new teacher needs (seed A):** 4. They are trench es1 (banks), trench es2, ledge_down es1 (banks) and
  ledge_down es2.
- **Rows T* needs.** At code_sha 525161a7 / eval_sha 4f04a278, `SITE9_tstar` already has trench es1 (`--banks`),
  trench es2 and ledge_down es1 (`--banks`), all at that build. **Only ledge_down es2 is missing.** At ≈ 0.05 h per
  row, the remaining 5 rows cost about 0.25–0.3 GPU-h, which matches the CHARTER's ≈ 0.3.
- **`names.tstar` is still `SITE6_tstar`** in v1.2, inherited from v1. That name has no shallow rows. The step-9 fill
  already pre-registers the switch to `SITE9_tstar` (`make_thresholds.TSTAR_RERUN`), and the shallow line needs that
  switch too.
- **Seed B: NO.** PLAN Gates "replication" says "b, c, e and a's field_hard / suite lines pass for seed B too". That
  names two of gate a's lines, not all of gate a, and the shallow line is neither. The chain spec's `seed_b.rows_note`
  (16 rows) and its budget are unchanged, so I made no spec edit and no re-lock. `chain/` is untouched: the
  `pipeline_site.yaml` and `make_preflight.py` modifications in `git status` belong to another session.

## 5. Checks run

- **Real rows: the line's code reproduces the CHARTER pre-check.** I read pilot-2 (`SITE7b_pilot2` model_27991) as
  "new" against `SITE9_tstar` under v1.2. The record is `shallow_gate_pilot2_check.json`, made by
  `scripts/shallow_gate_pilot2_check.py`. It validates the code; it is not a gate read.
  - **trench d 0–0.3, es1–2:** 0.64 vs 0.80, diff −0.160, SE 0.0305, margin 0.061 (2·SE binds), line 0.739 → **FAIL**.
    This equals the CHARTER "Pre-check rows" pooled row (0.64 vs 0.80, −0.16, SE 0.031). The real rows passed the
    launcher / manifest check: es1 `--banks`, es2 none, lowband manifest.
  - **ledge_down d 0–0.3:** INCOMPLETE. es2 is missing for both arms, as expected because it was never run.
  - So pilot-2 would have failed gate a on this line, which is the regression the decision is meant to catch.
- **Unit tests.** `tests/unit/test_site_teacher_tools.py`: 94 passed and 1 failed on CPU, in 32 s. The failure is
  `test_early_line_frozen_file`, the pin in §6, and is expected until the early-lines file is re-frozen. The new tests
  are:
  - `test_thresholds_v1_2_is_v1_1_plus_the_shallow_line_and_v1_1_is_unchanged`:
    - v1 and v1.1 sha256 values are pinned and still match, and the read-out defaults to v1.2;
    - `check()` passes, and the leaf diff is exactly the added block with its values;
    - deleting the block from v1.2 gives v1.1;
    - `provenance.previous` is v1.1's;
    - another moved leaf would be listed;
    - the builder refuses to overwrite and is deterministic.
  - `test_shallow_line_passes_on_no_regression_and_fails_on_a_regression`:
    - a −0.20 row FAILs and an identical row PASSes;
    - the statistic is pooled over es1–2 (n 200, `per_es`);
    - SE equals `paired_completion_se` on the (scenario, es, env_index) keys;
    - margin equals max(0.05, 2·SE);
    - `fail_lines` and `decision_inputs` show 8 required slots.
  - `test_shallow_line_floor_and_se_margins`: when the 0.05 floor binds, −0.04 PASSes and −0.06 FAILs. When SE binds,
    −0.08 on 96 discordant pairs PASSes.
  - `test_shallow_line_incomplete_and_invalid`:
    - a missing T* row gives INCOMPLETE and is named in `shallow_rows_not_ok`;
    - es2 with `--banks` on both arms is INVALID;
    - es1 without banks on both arms is INVALID;
    - the wrong manifest is INVALID;
    - unlike arms are INVALID through `pairing_problems`.
  - `test_shallow_line_is_gate_a_for_seed_a_and_not_replicated_by_seed_b`:
    - with every other gate-a line PASS, `gates_mode` gives a = FAIL, `a_fail_lines` = the two shallow lines and
      `a_fails_includes_shallow`;
    - `replication_mode` has no shallow line and a = PASS;
    - the `replication: true` flag would include them.
  - `test_readout_default_is_v1_2_and_v1_v1_1_have_no_shallow_line`: the CLI `--gates es12` default records v1.2 and
    has `a.shallow.*` lines, while `--thresholds` v1.1 and v1 still load and have none.
  - Updated existing tests: the v1.1 test now asserts `THRESHOLDS_V1_1` rather than the default, and the v1-vs-v1.1
    gate-e test loads v1.1 by name. The gate-e "relative lines" tests still read the default file, and they pass, so
    v1.2's gate e is v1.1's.
- **Invariants after the work:**
  - `code_sha` and `eval_sha` are unchanged.
  - v1 `98f2ea0a…`, v1.1 `dcb068d5…`, `pilot2_lines.json` `5762766f…` and `step8_early_lines.json` `3eef9e30…` are
    unchanged.
  - `chain/preflight/PF/` was not touched.

## 6. Open: the frozen early-line pin (binding before site iteration 3000)

**The pin.** `step8_early_lines.json` pins the sha256 of every dependency. `readout.py` is pinned at
`d9d1ee7e…`, and it is now `0ba24de1…`.

**What fails now:**
- `early_read.py --check-frozen` reports `['readout.py: sha256 0ba24de182f3 != frozen d9d1ee7e1791']`.
- `test_early_line_frozen_file` fails.
- The binding site-iteration-3000 read would set `overall.action` INCOMPLETE. CHECK.md §5.2 named this hazard.

**What my change touches.** Only `THRESHOLDS*`, the docstring, `gate_a`, the new shallow functions, `gates_mode` /
`a_decision_inputs` and `replication_mode` / `replication_lines`. Nothing the early read calls changed (`Telemetry`, the
T-reads, stall, `PRE`, `_load`).

**Numeric check: the early read is unchanged.** I re-ran `early_read.py --validate` (CPU, about 20 min) against the
edited readout. The output went to this session's scratchpad as `early_line_validation_post_v1_2.json`, not into the
campaign. Result: `VALIDATION all_pass True`, and the whole record equals `results/stop1b/r6/early_line_validation.json`
key for key:
- pilot-2 FIRE;
- trench T 0.0751 vs line 0.12969, and ledge_down T 0.0631 vs 0.10387, both bit-identical;
- pilot-1 strict UNREADABLE and pilot-1 legacy FIRE;
- every synthetic control as before.

So a re-freeze changes only the recorded sha of `readout.py`.

**The fix is not mine to make.** I was told not to edit `step8_early_lines.json`, and `--freeze` refuses to overwrite
it. Two options:
- **(a)** Re-freeze deliberately. Move the old file aside as a record, then re-run `early_read.py --freeze` with the
  same validation and OC records. Only `sha256["readout.py"]` and `frozen_at` change, and the rule is the constant
  `DEFAULT_RULE`. This is the CHECK-recommended path.
- **(b)** Revert the `readout.py` change until after the 3000 read. That leaves step 9 without the line until then.

Either must happen before the chain reaches site iteration 3000, and preferably before launch.

**Also not mine to edit.** `scripts/gate_e_v1_1_read.py:69,76` uses `RO.THRESHOLDS` as its "v1_1" arm. Re-run now, it
would label v1.2 as v1_1. The gate-e numbers are identical, because v1.2's gate e is v1.1's, but the recorded path and
sha would be v1.2's. The fix is `RO.THRESHOLDS` → `RO.THRESHOLDS_V1_1` in that script.

## Files

- `scripts/make_thresholds_v1_2.py` (new, `dd1daa2e…`).
- `thresholds_site_v1_2.json` (new, `5ff06a2a…`).
- `scripts/readout.py` (edited, now `0ba24de1…`).
- `tests/unit/test_site_teacher_tools.py` (edited).
- This directory:
  - `shallow_gate.md`;
  - `thresholds_v1_1_v1_2_diff.json`;
  - `shallow_gate_pilot2_check.json`;
  - `scripts/shallow_gate_pilot2_check.py`.

## Fix round (2026-10-30): CHECK.md B1 -- the shallow gate moved out of readout.py

**Why.** `scripts/readout.py` is a sha256-pinned dependency of the frozen step-8 early line
(`step8_early_lines.json`, `early_read.dep_files()`). The edit above moved it `d9d1ee7e… -> 0ba24de1…`, so
`early_read.py --check-frozen` failed, the binding site-it-3000 read would have been INCOMPLETE and `early_watch.py`
refused (CHECK.md B1). The frozen file may not be edited, so option (a) of the check was taken: readout.py keeps its
frozen bytes and the shallow-gate code lives in its own module.

**What changed.**
- `scripts/readout.py` restored byte for byte to HEAD 557efc92 = the frozen bytes, sha256
  `d9d1ee7e1791bbeeba1e83655efaa0f102a91423435930d62ed41075e52e4c83` (`git diff` empty). Its default is thresholds
  **v1.1** again; it has no shallow line, no `THRESHOLDS_V1_1`, no `decision_inputs` from gate a.
- New `scripts/readout_v1_2.py` (sha256 `7d68db673d10d3335934d050d1be7c295c2be4ce829219f998a443b5485cddf0`) holds the
  code verbatim in behaviour: `shallow_row_slots`, `shallow_launcher_problems`, `gate_a_shallow`, `a_decision_inputs`,
  `replication_lines`, `SHALLOW_FNS`. It loads readout under the shared module name `site_teacher_readout` and builds
  on its functions without changing them:
  - `gate_a` = `readout.gate_a` + the `a.shallow.<row>` lines inserted after the suite lines (before side22 /
    payload, the same order as before), then `status` and `fail_lines` over every line;
  - `gates_mode` (es12: readout's gates b-e + secondary with this gate a, + `decision_inputs`; es34 = readout's);
  - `replication_mode` (readout's with this gate a and `replication_lines(th)`; seed B still has no shallow line);
  - `THRESHOLDS` = v1.2 (default), `THRESHOLDS_V1_1`, `THRESHOLDS_V1`.
- **The step-9 gates entry point is now `readout_v1_2.py --gates es12|es34` / `--replication`** (same `--rows-root`,
  `--thresholds`, `--out`; its JSON `roots` also records readout.py's and its own sha256). `readout.py --gates es12`
  still reads every other line identically but has no shallow line, so `readout_v1_2.py --gates es12` refuses a
  thresholds file without `gate_a.shallow_rows` unless `--allow-no-shallow` is passed. All other readout modes
  (`--stop1b`, `--lowband`, `--stall`, `--f19`, ...) stay on readout.py.
- `results/r7/scripts/shallow_gate_pilot2_check.py` now loads `readout_v1_2.py`; re-run, its output is
  **byte-identical** to `shallow_gate_pilot2_check.json` (trench 0.64 vs 0.80, diff -0.160, SE 0.0305, margin 0.061,
  FAIL; ledge_down INCOMPLETE).
- `tests/unit/test_site_teacher_tools.py`: the six shallow tests use a new `R12` fixture (`readout_v1_2.py`); the two
  pre-existing tests touched above are back at their HEAD form (`RO.THRESHOLDS` is v1.1); the default test now also
  asserts the `--allow-no-shallow` refusal; one new test `test_shallow_gate_leaves_readout_frozen_and_only_adds_lines`
  (readout.py sha == the frozen pin; readout has none of the shallow names; R12's gate a = readout's line for line plus
  the shallow lines in that position; under v1.1 the two are identical apart from `fail_lines`).
- Resolved by the restore: open question 2 (`gate_e_v1_1_read.py` reads `RO.THRESHOLDS`, which is v1.1 again).
- Not changed: `thresholds_site_v1_2.json` (`5ff06a2a…`). Its `provenance` text (from `make_thresholds_v1_2.py`)
  still says "readout.gate_a reads it"; read that as `readout_v1_2.gate_a`. Left as is so the file's sha and
  `make_thresholds_v1_2.py --check` stay unchanged.

**Proof.** `early_read.py --check-frozen` rc 0 (problems []); `early_watch.py --run A --spec chain/pipeline_site.yaml
--read-it 3000` (scratch `--out`, `--max-wait-h 0.0005`) prints `frozen OK` and exits `NOT_REACHED` (no queue log
yet), no longer REFUSED; the watcher dry run prints `parity=PASS frozen=OK`; `test_site_teacher_tools.py` +
`test_site_teacher_early_watch.py` 117 passed, 0 failed; offline checks (each step of `offline_checks.sh --no-gen`,
run one by one) all rc 0, `SPEC_AUDIT PASS (281 lines, 0 failing)`; `pipeline.preflight(A) == []`, `(PF2) == []`.
code_sha `525161a7…`, eval_sha `4f04a278…`, dirty [], chain lock `2bf81c47…` and preflight lock `3cab2b93…`
unchanged (the spec did not change, no re-lock). 0 GPU-h.
