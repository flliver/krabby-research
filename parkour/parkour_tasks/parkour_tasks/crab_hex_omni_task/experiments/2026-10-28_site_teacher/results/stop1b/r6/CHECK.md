# Independent check of the three R6 CPU deliverables (gate e v1.1, the decision-4 early line, R7 M1)

2026-10-30. CPU only (`CUDA_VISIBLE_DEVICES=""`), no Kit, no GPU, no git writes. Checked against CHARTER 2026-10-30
"STOP 1b decisions" (decisions 1 and 4), PLAN "Gates" / decision rules, PLAN_rev1 "R7" and "Step 8 changes", the
product code and the runs, not against the implementers' summaries.

**Verdict: PASS. No blocking defect found.** Two non-blocking hardening notes (section 5).

## 0. Invariants

| Item | Value | How |
|---|---|---|
| `code_sha` | `525161a72c9b749f603873bd74a978ec240f13b977d3a30c5f5245a5f650b7cf` (unchanged) | `run_candidates.code_sha()` |
| `eval_sha` | `4f04a278f439078dbf6a6fe8abe67dbbecce1e841d552ff5300f588dfad220c5` (unchanged) | `run_candidates.eval_sha()` |
| working tree | `git status`: no modified file under any CODE / EVAL pathspec; the only tracked modifications are `CHARTER.md`, `scripts/readout.py`, `tests/unit/test_site_teacher_tools.py` | both hashes are over HEAD's tree, so this closes the "uncommitted product edit" gap the hashes alone would not see |
| `thresholds_site_v1.json` | sha256 `98f2ea0a…f612`, not in `git status` (byte-identical to HEAD; the CHARTER STOP 0 / STOP 1 entries record `98f2ea0a`) | `sha256sum`, `git status` |
| `thresholds_site_v1_1.json` | sha256 `dcb068d5…d95b` | `sha256sum` |
| `pilot2_lines.json` | `5762766f…ae7` (unchanged) | `sha256sum` |
| `step8_early_lines.json` | `3eef9e30…1957`; `early_read.py --check-frozen` → `problems []` | re-run |
| `scripts/early_read.py` | `0df740ce…8c0e` = the sha the frozen file pins | `sha256sum` |
| unit tests | `tests/unit/test_site_teacher_tools.py`: **89 passed** in 30.9 s, CPU | re-run |

## 1. Gate e (thresholds v1.1) — PASS

- **v1.1 differs from v1 only in the absolute crash line.** My own leaf walk (independent of
  `make_thresholds_v1_1.py`): 395 leaves in v1, 411 in v1.1; the 16 extra leaves are all under the top-level
  `provenance` block; no leaf is missing; the only value difference is `gate_e.abs_line: 0.1 -> None`. `version`
  and `frozen_at` are v1's. Top-level key order is v1's plus `provenance` last. `make_thresholds_v1_1.py --check`
  re-run: `V1_1 OK … (411 v1 leaves compared)`, rc 0.
- **v1 is byte-identical** (above).
- **The read-out uses v1.1 with the relative lines intact.** `readout.py` diff (uncommitted, reviewed in full):
  `THRESHOLDS` → v1.1, new `THRESHOLDS_V1`; `gate_e` keeps the two relative conditions unchanged and adds the
  absolute one only when `abs_line` is not null; `abs_line` is still read strictly (`g["abs_line"]`, so a lost key
  is a KeyError → INCOMPLETE through `guarded`). No other reader of `abs_line` exists in `readout.py` (the
  `--template` skeleton still prints 0.10, which is a skeleton, not a line). `gates_mode` (`e` for seed A) and
  `replication_mode` (`e` for seed B) both call `gate_e`, so PLAN's "e fails" row is read off the relative lines
  under the default file, as decision 1 says. No code implements the step-9 decision table, so there is nothing else
  to re-point.
- **Re-run on the rows** (`gate_e_v1_1_read.py`, now that es2 of both blocker rows is on disk): es1–2 pooled, n 186
  after the step-0 deaths: crash 0.9247 vs 0.9032 (+0.0215, SE 0.0172) PASS; falls 0.1935 vs 0.1667 (+0.0269,
  SE 0.0380) PASS; **v1 FAIL on the absolute line only, v1.1 PASS on identical numbers**; conditions dropped
  `['crash <= 0.1 (absolute)']`, added `[]`. These equal `results/stop1b/r6_precheck_read.json`
  `gate_e_v1_pilot2_es12` and the CHARTER pre-check entry (crash +0.022 SE 0.017, falls +0.027 SE 0.038). The
  critique's es1 falls concern (2.3) is resolved by es2 (−0.033): pooled +0.027 is under the 0.05 floor.
- **Tests cover both directions**: `test_gate_e_v1_1_passes_a_case_v1_fails_only_on_the_absolute_line` (v1 FAIL
  {rel PASS, abs FAIL, falls PASS} → v1.1 PASS, same numbers, v1 output unchanged),
  `test_gate_e_v1_1_still_fails_on_either_relative_line` (crash +0.30 → FAIL; falls +0.30 → FAIL),
  `test_gate_e_absent_abs_line_key_is_not_a_silent_drop`, and the byte / leaf-diff test.

## 2. The decision-4 early line (`early_read.py`, `step8_early_lines.json`) — PASS

- **Tool sha.** The frozen file pins `early_read.py` `0df740ce…`; the file on disk hashes to the same;
  `--check-frozen` reports 0 problems; `load_frozen` also requires `rule == DEFAULT_RULE` and every dependency sha
  (readout.py, t1_null_replay.py, fstar_rules.py, stall_monitor.py, site_task_math.py, site_terrains.py,
  omni_terrain_knobs.py, pilot2_lines.json).
- **The rule is exactly "both kinds at or below the p95 of the no-skill-gain null → stop and ask".**
  `kind_status`: AT_OR_BELOW iff `T_obs <= line_m + 1e-12`; `line_m = W_obs + max over {12, 13} envs of q95(D)`,
  D = T − W per null replica (4000 replicas); `line_verdict`: FIRE iff all AT_OR_BELOW, NOT_FIRED iff any ABOVE, else
  UNREADABLE (Kleene AND, unit-tested on all 9 combinations); `line_action`: FIRE → STOP_AND_ASK; `overall`: B5 or
  the line → STOP_AND_ASK, UNREADABLE line → REPORT, stall / T4 → RECORD_NOTIFY. Matches CHARTER decision 4 and
  PLAN_rev1 A2-2 ("record and ask only"; the stage keeps running).
- **UNREADABLE is handled**, not silent: per kind on tag coverage < 0.9, < 100 kind ends, < 30 votes, < 100 flat
  ends or missing `site_cnt_*` tags (`calibration_inputs`), with the reasons listed; an UNREADABLE kind with the
  other kind ABOVE still reads NOT_FIRED (correct: the conjunction is false); UNREADABLE + AT_OR_BELOW reads
  UNREADABLE (never a fire on one kind). `early_read` returns INCOMPLETE when the run has fewer its than `read_it`;
  `truncate` discards anything at or past `read_it`, so a late read never peeks.
- **Start levels 0–2.** The null chain starts every env at U{0,1,2} (`run_chain`: `rng.integers(0, 3, n)`, the
  pinned `t1_null_replay.chain` draw; levels ≥ 10 → U{0..9}, clip 0 = the product's `_resample_command`). The real
  site stage (`p2a`) has no `KRABBY_MAX_INIT_TERRAIN_LEVEL` in its overlay; `Spec.overlay` (pipeline.py 223–233)
  adds `payload.training` only to `overlay_from` stages (p3a / p3b); the training default is
  `max_init_terrain_level=2` (`parkour_tasks/default_cfg.py:48`; the `None` at `crab_hex_omni_env_cfg.py:277` is in
  the PLAY cfg helper, eval only). So the stage starts U{0,1,2} as the null does. Envs per column: 256 / 20 →
  {12, 13} (`envs_per_column`, default mix has one trench and one ledge_down column; `run_num_envs` reads the run's
  `params/env.yaml`, falls back to the spec's 256). `num_steps_per_env` 24 is asserted against `params/agent.yaml`
  (pilot-1, pilot-2 and F19's p2a all 24; the 120 in `rsl_rl_ppo_cfg.py:286` is the STUDENT runner).
- **Null equivalence.** `test_early_line_null_matches_t1_null_replay`: with the pinned R2 model as a slope, the rim
  probabilities and the per-replica T1 statistic equal `t1_null_replay`'s to 1e-12 (same draws, same order). I read
  both chains side by side: same start, same loop rule, same first-horizon draw, same vote inputs
  (`promotion_site_rule("loc")`, path-loaded product code).
- **Re-run of the tool** (`early_read.py --validate`, my own run, record in my scratchpad):
  - pilot-2 at read 2000 / window [667, 1333): trench T 0.0751 vs line 0.12969, ledge_down 0.0631 vs 0.10387, both
    AT_OR_BELOW → **FIRE**; B5 0.206 MET. Bit-identical to the implementers' record.
  - pilot-1 strict: **UNREADABLE** (no count tags) → REPORT; pilot-1 with the validation-only legacy-level
    conversion: trench 0.1055 vs 0.1494, ledge_down 0.0901 vs 0.1211 → FIRE.
  - pilot-2 at windows [333, 1000) and [1000, 1667): FIRE.
  - synthetic controls (40 seeds each): no-gain fixed curve fires 0.900 (want ≥ 0.75); improving curve (+0.15 m
    over its 0–R) fires 0.000 (want ≤ 0.1); no count tags → UNREADABLE; trench ABOVE with ledge_down UNREADABLE →
    NOT_FIRED; too few flat-column ends → UNREADABLE. `VALIDATION all_pass True`, rc 0, every number equal to
    `early_line_validation.json`.
- **Can it fire on a walker that IS learning / never fire on one that is not?** From the OC record (2000 replicas
  per control, which I did not re-run; the validation above re-ran the 40-seed controls):
  - no skill gain (H0): per kind 0.93–0.95, conjunction 0.88–0.90 → a no-gain run is missed about 10–12 % of the
    time. That is the p95-per-kind design decision 4 names; a 97.5 % quantile per kind would give ≈ 5 % and was
    considered and rejected by the implementer (report §5); it is a user choice, not a defect.
  - on-track walker (+0.25 m of curve by 8000, i.e. ≈ +0.047 m between the window centre and the read): asked
    0.15 (pilot-2-like), 0.04 (weak), 0.26 (strong). Late gains of +0.02 / 0.04 / 0.06 / 0.08 m after the window:
    0.68 / 0.34 / 0.10 / 0.02. A gain finished before it 1000 is invisible (0.95), by design.
  - So the line CAN ask on a learning walker (4–26 %) and CAN miss a non-learner (10–12 %); neither is "always" or
    "never". The cost of a false ask is a decide-record-notify while the stage keeps running (A2-2), the cost of a
    miss is the 6000 report-only read. I judge the calibration sound for a c6x walker because it is fitted from the
    stage's own window (f and W_obs), not from pilot-1 / pilot-2 (critique 2.4), and the position-matching fit is
    the right identification under the loc rule (the fail rate is set by the vote geometry, report §5).
  - Calibration bounds: when W_obs lies above the s = 0 null or below the s_cap null the line is read at the bound
    and flagged (`calibration_note`), never silently.
- **Window [1000, 2000).** The rationale (F19's own c6x → p2a `crab_failure_flat` transient settling by ≈ it 1000)
  was not re-derived from the tfevents here; the OC-by-window record shows what it claims (earlier windows under-ask
  the transient-recovered walker, later ones over-ask the on-track one).

## 3. R7 M1 re-sort (`r7_m1.py`, `r7_m1.md`) — PASS

- **The right fall table.** p3a and p3b are `overlay_from: p2a` (`pipeline_site.yaml` stages p3a / p3b, `resume`
  p2a / p3a, `iters: N_p` = 3000). `Spec.overlay` (`experiments/tools/pipeline/pipeline.py:223-233`) copies the
  site stage's overlay verbatim and adds `KRABBY_PAYLOAD_KG` plus every `payload.training` key, so p3a / p3b train
  on `KRABBY_FLAT_TERRAIN_GEOM: site`, the default 20-column mix, `KRABBY_SITE_LADDER: b4`,
  `KRABBY_SITE_PROMOTE_RULE: loc`, site DR and `KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'` (`pipeline_site.yaml:153-158`).
  The model's tables are site tables (T*'s site rows at d 0.6–1 from `promo_replay.json`, the U2 low-band rows,
  pilot-2's site training count tags); F19's field-geometry p3a / p3b enter only as the payload-only M1 = 2
  reference. Correct.
- **The LIVE lines are the real ones.** `pipeline_site.yaml:863-871` `live.collapse: after 300, roll 200,
  ep_len_frac 0.5, crab_failure_max 0.6` = `live_watch.DEFAULTS["collapse"]` (`live_watch.py:53`).
  `live_watch.judge_collapse` (`live_watch.py:147-165`): n/a before `first + after`; rolling-`roll` mean of the
  points since `first` of `Train/mean_episode_length` and `Episode_Termination/crab_failure`; kill if
  `r_len < ep_len_frac × source_tail_len` or `r_cf > crab_failure_max`; the source tail is
  `tail_mean(source T_EPLEN)` = the resumed-from stage's last-200 mean (`live_watch.py:83`, `check` line 233,
  `pipeline.source_series` 2034–2040). `r7_m1.py` reads `live.collapse` from the spec itself (line 556,
  `{**LW.DEFAULTS["collapse"], **sv["collapse"]}`; `r7_m1.json inputs.collapse_rule` = the four values above) and
  re-reads the empirical rows through `LW.judge_collapse` (line 529). `after` is one top-level value for every
  resumed driver stage (`check(... cfg.get("collapse"))`), so the report's "moving `after` delays the kill on every
  stage" is right.
- **Robustness of the conclusion.** p3b at M1 = 9, rolling-200 crab_failure max over its 300–500, p95 across the
  variants: 0.415 (T* table) / 0.428 / 0.431 / 0.436 (pilot-2 tables) / 0.445 (payload start) / 0.457 (deloc) /
  0.560 / 0.641 (worse site stages). Every one is ≥ 0.40, so "the 0.2 margin is breached on p3b" holds under every
  table and condition tried; p3a breaches it too under main_start (0.406) and deloc (0.403). The ratio clause is
  never within 0.2 (p05 ≥ 0.873 vs 0.5). The M1 = 2 model baseline (p3b p95 0.357–0.373) sits at the top of the
  empirical rolling-max range 0.288–0.360 (F19 p3b 0.337, pilot-1 0.360, pilot-2 0.288, read with
  `judge_collapse` itself), so the model is slightly pessimistic on the baseline, and the M1 increment (+0.04 to
  +0.09 on the p95) rests on the model, as the report says. The recommended lever (cap 3) clears every variant
  computed at cap 3 (main 0.368, main_start 0.387, four tables 0.360–0.372); deloc at cap 3 was not run (M1 = 2
  deloc 0.365, M1 = 5 0.400, so cap 3 lands between). A wrong "fires" here costs only a lower start level, a wrong
  "does not fire" would cost a LIVE kill, so the recommendation errs in the safe direction. The residual the cap
  cannot fix (a site stage at flat fall ≈ 0.23 passing B5 yet leaving p3b ≈ 0.11 from the line) is correctly
  recorded as the user's call, not hidden.
- Not changed by R7: the spec, its lock, `live.collapse`; the spec edit and re-lock are the sonnet step.

## 4. What I re-ran (all CPU)

`make_thresholds_v1_1.py --check`; my own leaf diff; `gate_e_v1_1_read.py` (es1–2, both thresholds files);
`early_read.py --check-frozen`; `early_read.py --validate` (pilots + the 40-seed synthetic controls); the full unit
file; `code_sha()` / `eval_sha()`; `git status` on the product pathspecs; sha256 of every pinned file. I did not
re-run the 2000-replica OC study or the R7 Markov model (3 min, 100 replicas; its inputs, rule and empirical rows
were verified against the code instead).

## 5. Non-blocking notes (hardening; no change required before step 8)

1. **B5 is read inside `other_items`' `try`.** `early_read` wraps `other_items` (B5, T1, M, T3, T4, stall, holds) in
   one `try`; on any exception `other = None`, `other_error` is recorded, and `overall(ns, None)` evaluates the NS
   line only, so a B5 FIRE could be lost with the error visible only in the JSON (not in `verdict_line`). Every
   item inside is `guarded` or trivial, so the path is practically unreachable on a normal run, but B5 is a binding
   stop-and-ask line and would be safer read outside that `try` (or `overall` should emit `REPORT "B5 unreadable"`
   when `oth is None`). The event-table test covers B5 only through the normal path.
2. **`readout.py` is a pinned dependency of the frozen file.** `scripts/` is outside the chain lock by design so
   step-9 work can edit it during the ~23-h chain; any edit to `readout.py` before the 3000 read makes
   `load_frozen` report a problem and the read's `overall.action` INCOMPLETE (the NS and B5 values are still
   computed and printed, so it is loud, not silent). Whoever edits `readout.py` before site it 3000 must re-freeze
   (`early_read.py --freeze`) or the binding read will not act.
3. Both items from the implementers' open questions stand: no CHARTER / LOG entry yet records v1.1 (`dcb068d5`) or
   the frozen early lines (`3eef9e30`); nothing in step 9 measures refusal once the absolute line is gone
   (critique 2.6).
