# Step 8 early read: the decision-4 no-skill-gain line (frozen 2026-10-30)

CHARTER 2026-10-30 "STOP 1b decisions", decision 4: a pre-registered stop-and-ask at site-stage iteration 3000 if
"trench and ledge_down metres [sit] at or below a no-skill-gain null, re-pinned on CPU for the v2 c6x walker". This
note is that line: its design, the tool, the validation and the freeze. CPU only, 0 GPU-h. Product code untouched
(code_sha `525161a7…`, eval_sha `4f04a278…` before and after).

**Files**
- Tool: `scripts/early_read.py`.
- Frozen lines: `step8_early_lines.json`, sha256 `3eef9e309aaad2d59c3a9786f56071b0593de0f2767e0021788fddd2bcf11957`.
  - Tool sha256 `0df740ce…`; the sha256 of each dependency is listed in the file.
  - `--check-frozen` reports 0 problems.
  - `pilot2_lines.json` is unchanged (`5762766f…`).
- Records (this folder): `early_line_validation.json`, `early_line_oc.json`, `early_line_oc_windows.json`, plus their
  `.log` files.
- Tests: `tests/unit/test_site_teacher_tools.py -k early_line`, 18 tests. The whole file passes after the freeze
  (89 passed, frozen-file test included).

**Read command at step 8:** `early_read.py --run <p2a run dir> --read-it 3000 --out results/step8/early_read_3000.json`.
The same command with `--read-it 6000` is report-only.

## 1. The rule

**Why the null is self-calibrated.** No source measures the c6x walker's fall-vs-depth curve. The R2 null
(p95 0.103 / 0.096 m) was pilot-1's curve: a T* warm start with 0–180 kg payload (MEMO_CRITIQUE 2.4). The step-8
site stage is different in several ways:
- a fresh c6x head;
- v2 obs;
- site DR;
- no payload;
- start at U{0,1,2} (MAX_INIT reaches only p3a / p3b);
- B4 + loc + corridor.

So the null is pinned from the stage's own early telemetry.

**Calibration (per kind; window = relative site its [1000, 2000)).**
- `W_obs` is the mean of `site_metres/<kind>` over the window.
- The flat share `f` is Σ`site_cnt_failed/flat` / Σ`site_cnt_end/flat` over the window. Counts are the logged value
  × 24, as `readout.Telemetry`.
- The fall model is t1_null_replay's pinned P3-2 family, with the walker's own `f`:
  - a hazard-independent fall with probability `f` at U(0, 40 s);
  - the rest is a rim fall at r_haz − 0.2 m that always votes down;
  - F_s(x) = clip(f + s·(x − x0), f, 1) on the B4 primary metres.
- The one free parameter, the slope `s`, is fitted so that the null chain's expected window mean equals `W_obs`
  (position matching). The fit uses 25 slopes, 0 plus 24 log-spaced up to the slope where F at level 1 hits its
  reach cap. E[W | s] is made isotonic and interpolated log-linearly.
- The curve is then held fixed for all 3000 its. That fixed curve is what "no skill gain" means here.

**Replay.** This is `t1_null_replay`'s chain, reused through its own functions:
- the product `promotion_site_rule('loc')`;
- the product B4 ladder;
- the fstar ghost paths;
- start U{0,1,2};
- first-episode horizon 40 s − U{0..1999} steps;
- 24 × 0.02 s per iteration;
- 4000 replicas at 12 and 13 envs per column.

The env counts come from 256 envs over DEFAULT_SITE_MIX's 20 columns, where trench and ledge_down have one column
each. The tool checks the count against the run's `params/env.yaml`.

**Parity check.** The tool's chain reproduces `t1_null_replay.chain`'s per-replica T1 statistic exactly (max diff
< 1e-12, unit test), with the same draws in the same order.

**Statistic and line.** Per replica, D = T − W:
- T is the last-100 mean metres (its 2900–2999), the same statistic as T1;
- W is the window mean.

The line is `W_obs + p95(D)`, taking the larger of the 12- and 13-env p95. Using D instead of T alone matters: the
same chain samples both window noise and read noise, so the calibration noise in `W_obs` is carried into the null.

**Per-kind status and verdict.**
- Each kind reads AT_OR_BELOW if T_obs ≤ line, otherwise ABOVE.
- **FIRE** (stop and ask) if both kinds read AT_OR_BELOW.
- **NOT_FIRED** if either kind reads ABOVE. The conjunction is then false whatever the other kind reads.
- **UNREADABLE** otherwise. This is recorded and notified by name: neither a stop-and-ask nor a pass is recorded.

**Minimum-count rule.** For each kind, over the window:
- at least 100 episode ends (pilot-2 had about 190 per 1000 its; the null model expects about 207);
- at least 30 votes, up + down (pilot-2 had about 120);
- at least 100 ends on the flat column (about 700 expected);
- at least 90 % of the window's iterations and of the read window's iterations present in `site_metres`.

A kind that misses any of these is UNREADABLE, and the reason is printed. A run without the count tags (pilot-1) is
UNREADABLE.

**Calibration bounds.** If `W_obs` lies above the s = 0 null (F = f everywhere) or below the s_cap null, the slope is
clipped to that bound. The line is still read, and it is flagged `calibration_bound`. Neither bound occurred on any
real or OC input.

**Action.** FIRE means record, notify, and stop and ask. The stage keeps running while you decide (PLAN_rev1 A2-2: a
kill loses the stage).

### Why the window is [1000, 2000) (chosen before any step-8 number exists)

**The transient.** F19's own c6x → p2a stage (main checkout `2026-10-21_23-06-12_seed19_X06_p2a_A15pB`) gives the
crab_failure_flat transient. By 250-it bin it reads 0.273, 0.247, 0.213, 0.147, then 0.098. The median over its
1000–5000 is about 0.11, and the first bin within 20 % of it is [1000, 1250). A window starting earlier holds the
walker's non-skill recovery (site DR, a new terrain). The null calibrated on it is pessimistic, so the read would
miss a walker that only recovered.

**Two biases, from the OC (`early_line_oc_windows.json`; pilot2-like walker; conjunction fire rates, 1000 replicas):**

| window | H0 (no gain) | transient −0.03 m recovering by 1500 | gain 0.05 m done by 1000 | on track (0.25 m by 8000) |
|---|---|---|---|---|
| [500, 1500) | 0.867 | 0.592 | 0.809 | 0.026 |
| [750, 1750) | 0.881 | 0.703 | 0.914 | 0.059 |
| [1000, 1500) | 0.869 | 0.717 | 0.912 | 0.081 |
| **[1000, 2000)** | **0.907** | **0.804** | **0.952** | **0.150** |
| [1250, 2250) | 0.899 | 0.853 | 0.960 | 0.281 |
| [1500, 2500) | 0.915 | 0.899 | 0.971 | 0.448 |

- **Early learning inside the window biases toward not firing.** A non-skill transient that recovers inside the
  window looks like gain afterwards.
- **A gain finished before the window is invisible by design.** It fires about 0.95.
- **Later windows fire more, on everything.** The on-track walker is then asked often: 0.45 at [1500, 2500).

The costs are not symmetric:
- a fire costs a question while the stage keeps running;
- a miss lets a no-skill seed A run on (about 20 GPU-h of chain, with the critique's 2.4 caveat).

[1000, 2000) is the latest window that still leaves the on-track walker mostly unasked (0.85). It also starts at
F19's measured transient end.

**Noise.** A shorter window adds window noise. [1000, 1500) fires less often under H0 than [1000, 2000) (0.869 vs
0.907).

## 2. Operating characteristics at the frozen geometry (`early_line_oc.json`, 2000 replicas per control)

Each replicate is read the way the tool reads a run: the slope is fitted from its own W, then line = W + qD(s).
Fire rates are given per kind (trench / ledge_down) and for the conjunction, which is the product because the kinds
are independent.

| control | pilot2-like (f 0.19; W 0.10 / 0.08 m) | weak (f 0.26; W 0.06 / 0.045) | strong (f 0.12; W 0.15 / 0.12) |
|---|---|---|---|
| line − W under H0 (m) | 0.027 / 0.025 | 0.015 / 0.013 | 0.037 / 0.036 |
| **H0: fixed curve** | 0.950 / 0.942 → **0.895** | 0.942 / 0.951 → **0.895** | 0.932 / 0.945 → **0.881** |
| on track: +0.25 m by it 8000 | 0.386 / 0.388 → **0.149** | 0.216 / 0.191 → **0.041** | 0.524 / 0.495 → **0.260** |
| late gain +0.02 m (window end → 3000) | 0.832 / 0.817 → 0.679 | 0.700 / 0.681 → 0.477 | 0.851 / 0.851 → 0.724 |
| late gain +0.04 m | 0.586 / 0.587 → 0.344 | 0.250 / 0.229 → 0.057 | 0.709 / 0.714 → 0.506 |
| late gain +0.06 m | 0.308 / 0.338 → 0.104 | 0.030 / 0.048 → 0.001 | 0.541 / 0.548 → 0.297 |
| late gain +0.08 m | 0.133 / 0.154 → 0.021 | 0.003 / 0.007 → 0.000 | 0.368 / 0.366 → 0.135 |
| gain 0.05 m done by it 1000 | → 0.947 | → 0.972 | → 0.920 |
| transient −0.03 m recovering by 1500 | → 0.794 | → 0.819 | → 0.785 |

How to read the table:
- **Miss** (no gain, line not fired) is about 0.10–0.12. Each kind is held at about 5 % by construction, and
  requiring both kinds roughly doubles that.
- **False fire on a gaining walker** depends on how far the column moves between the window and the read. For the
  pilot2-like walker the line resolves about +0.06 m (fires 0.10), and +0.02 m is noise (0.68).
- **The on-track walker** (the 0.25 m the primaries need, reached linearly by 8000) is asked 0.15 of the time
  (0.04 to 0.26 across walkers).
- **A strong walker sits higher on the ladder**, where the column is noisier (line − W 0.037 m), so it needs about
  +0.08 m to be resolved.

## 3. Validation (`early_line_validation.json`)

**Mapping 3000 → 2000 for the pilots.** The read is at their last iteration: its 1900–1999 stand for site its
2900–2999. The window is scaled by 2/3, from [1000, 2000) to [667, 1333), which keeps the window : gap : read
geometry. Everything else is the frozen rule. The pilots are T* warm starts, not c6x walkers, so this checks the
machinery, not the calibration's target.

| read | trench W → T (line) | ledge_down W → T (line) | f | verdict | want |
|---|---|---|---|---|---|
| pilot-2 | 0.102 → 0.075 (0.130) | 0.078 → 0.063 (0.104) | 0.189 | **FIRE** | FIRE ✓ |
| pilot-1, strict | no `site_metres` / `site_cnt_*` | — | — | **UNREADABLE** | UNREADABLE ✓ |
| pilot-1, legacy levels (validation only: old-ladder metres of `site_level`, flat share from the `site_fail_frac/flat` ring) | 0.116 → 0.105 (0.149) | 0.090 → 0.090 (0.121) | 0.222 | **FIRE** | FIRE ✓ |
| pilot-2, window [333, 1000) | 0.102 → 0.075 (0.130) | 0.082 → 0.063 (0.112) | 0.142 | FIRE | report |
| pilot-2, window [1000, 1667) | 0.099 → 0.075 (0.126) | 0.057 → 0.063 (0.074) | 0.243 | FIRE | report |

**Pilot-2.** Both pilots read "no skill gain", as STOP 1b did. Pilot-2's columns fell after the window: D −0.027 and
−0.015 m, against p95(D) 0.028 and 0.026. The fitted slopes are 3.07 and 3.34 per m (the R2 pinned slope was 3.77).

**Residuals of the vote geometry** (simulated vs observed window shares, pilot-2):
- trench is close: fail 0.43 vs 0.42, up 0.31 vs 0.33, down 0.33 vs 0.34, held 0.36 vs 0.33;
- ledge_down is off on down: 0.33 vs 0.43, with held 0.35 vs 0.24. The real column demotes more per episode than the
  ghost-path model.

Position matching absorbs this offset into `s`. These residuals are recorded on every read.

**Other early-read items on the pilots (reused `readout.py`):**
- B5 crab_failure_flat over the last 300 its: 0.206 (pilot-2) and 0.226 (pilot-1), both below 0.34, so both MET;
- T4 0.996 MET (pilot-2);
- the stall rule fires on ledge_down on pilot-2, a record / notify event;
- the hold shares are reported.

**Synthetic end-to-end controls at the frozen geometry, 3000 its.** These run telemetry → flat share → calibration →
null → line. The synthetic walker uses pilot-2's fitted slopes (trench 3.0, ledge_down 3.3) and f 0.19.

| control | result | want |
|---|---|---|
| **negative**: fixed curve, 40 seeds | conjunction FIRE rate **0.900** (each kind 0.95) | ≥ 0.75 ✓ (OC predicts 0.895) |
| **positive**: falls improve with iterations (the curve moves 0.15 m right, linearly over its 0–3000), 40 seeds | FIRE rate **0.000** (a kind reads at or below the line 0.10 / 0.075 of the time) | ≤ 0.10 ✓ |
| count tags dropped | UNREADABLE | ✓ |
| gaining trench (ABOVE), ledge_down's `site_cnt_end` dropped | NOT_FIRED (decided by trench) | ✓ |
| flat column of 3 envs (< 100 window ends) | UNREADABLE (named: flat ends) | ✓ |

`all_pass` is true.

**Unit tests** (reduced null, deterministic seeds):
- the truth table;
- the event table;
- B5 and the hold shares;
- envs per column;
- t1_null_replay parity;
- the inversion;
- the negative control fires on 4 / 4 seeds;
- the positive control does not fire on 4 / 4 seeds;
- three minimum-count cases;
- the frozen file.

## 4. The other early-read items (PLAN_rev1 Step 8 changes)

Earlier scripts already implement each item; the tool reuses that code on the telemetry truncated to relative
its < 3000.

| item | source | at the 3000 read |
|---|---|---|
| **B5 fall line** | `pilot2_lines.json` `early_read` (frozen 5762766f…); crab_failure_flat mean over its 2700–2999 ≥ 0.34 | **stop and ask** |
| stall monitor (specified rule; M-form co-read) | `readout.stall_report` with `pilot2_lines.json` `stall` | firing on trench or ledge_down: record, notify |
| T4 | `readout.t4_read` (0.80, or C3 − 0.10 when C3 < 0.90) | below the line: record, notify |
| T1 (STOP-1b line 0.198 / 0.148 m) | `readout.t1_read` | report only. It is pilot-1-calibrated (critique 2.4); the binding metres line is the decision-4 line |
| M | `readout.m_read` | report |
| T3 | `readout.t3_read`; STOP-1b windows scaled by read_it / 2000 → [750, 1875) vs [1875, 3000) | report |
| blocker telemetry; hold shares (`stand / move / turn / move_turn_frac_actual`, last 300 its and run) | `readout.blocker_report`; new | report |

**Precedence.** B5 or the decision-4 line → STOP_AND_ASK, then an UNREADABLE decision-4 line → REPORT, then stall /
T4 → RECORD_NOTIFY, otherwise CONTINUE_RECORDED. A frozen file that fails validation (any dependency sha256 changed,
or the rule ≠ the tool's) turns the read INCOMPLETE and names the reason.

## 5. Alternatives rejected

- **Absolute pilot-2 metres (0.075 / 0.063 m), or the R2 null p95 (0.103 / 0.096 m).** Both are a T* warm start's
  position under payload. A weaker c6x walker under site DR would sit below them and fire while it is still learning.
  The OC's weak walker sits at 0.06 / 0.045 m. A stronger walker could sit above them with no gain at all (critique
  2.4).
- **Calibrating `s` from the pooled fail rate.** Under B3loc a column settles where up and down votes balance, and the
  fail rate there is set by the vote geometry, not by `s`. Pilot-2's trench fail share, by 500-it quarter, read 0.34, 0.44,
  0.45 and 0.44 while its column moved 0.082 → 0.104 → 0.078 m. The fail rate did not track the position. The fail rate therefore does not identify the curve; the column's position
  does. Fail, up, down and held shares are kept as residual checks.
- **A per-level fall curve.** Hazard kinds have no per-level counts: `site_cnt_end_l*` and `site_cnt_crash_l*` exist
  only for chests and walls.
- **A slope test on the metres series.** It has no null distribution, and pilot-1's 1000-it slope crossed 5e-4 in
  26–63 % of windows (PLAN_rev1 T1 row, "no slope branch").
- **A late window, e.g. [2000, 3000).** Tautological: it compares the read with itself and always fires.
- **The absolute T p95 at the fitted slope instead of D.** It ignores the calibration noise in `W_obs`. The
  recorded `T_q` on pilot-2 is 0.124 / 0.099 m, close to the D line, so the choice matters little at these counts.
- **A per-kind 97.5 % quantile, which would give a 0.95 conjunction.** Rejected: decision 4 and the brief name the
  p95 per kind, so the conjunction's miss of about 0.10 is reported instead of tuned away.

## 6. Not checked / caveats

- The fall family is the P3-2 linear curve with a rim offset of 0.2 m. MEMO §2 reports a sharper cliff at
  0.12–0.17 m. A cliff above `W_obs` makes the real column stickier than the linear null, which pushes toward firing.
- The flat column's fail share stands in for the hazard-independent fall rate on hazard tiles, as in R2.
- The episodes in the OC and synthetic controls come from the same ghost-path model as the null. They test the
  rule's statistics, not the model's fit to Isaac. The ledge_down down-vote residual (§3) is the measured gap.
- Env-to-column assignment (12 vs 13) is not read from the run. The line takes the larger p95.
- The 6000 read uses the same frozen window and is report-only. Decision 4 names 3000.
- Nothing here re-pins T1's STOP-1b line. It stays a report at the early read.
