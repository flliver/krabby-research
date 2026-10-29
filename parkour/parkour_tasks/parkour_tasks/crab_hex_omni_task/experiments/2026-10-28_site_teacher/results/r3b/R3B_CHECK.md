# R3B_CHECK: independent check of the R3b spec edit (CPU, 2026-10-29)

Checker of `results/r3b/R3B_SPEC.md` against PLAN_rev1 R3b / R7 / "Step 8 changes", CHARTER 2026-10-29 "R2 done; review;
four decisions" (decisions 3 and 4) and "R3 CPU acceptance", and user decision Q1 a. Everything below was re-run or
re-read here, not taken from the implementer's summary. No git writes, no Kit, no GPU, no `pipeline.py run`. Scratch
copies for the mutation tests were discarded.

**Verdict: PASS. No blocking finding. PF2 may be launched on the spec as it stands.**

## What was run

| Tool | Result |
|---|---|
| `chain/offline_checks.sh` (full: make_preflight, gen A, gen PF2, --check x3, check A, check PF2, spec_audit --row-dry) | every step rc 0; `SPEC_AUDIT PASS (279 lines, 0 failing)`; `OFFLINE_CHECKS fail=0`. The regen was byte-identical: `git status` afterwards shows the same file set as before and nothing new under `chain/preflight/PF/` (try 2's record untouched; its tracked `candidates.yaml` / `plan.json` are not modified) |
| `pipeline.preflight(spec, run)` (the `run` subcommand's own refusal path: placeholders, lineage, graph, `gen --check`, the full `guard_problems` incl. the disk check), called without `launch_queue` | PF2 clean (would launch); A clean. No queue pid for either |
| `run_candidates.code_sha() / eval_sha() / tools_sha() / dirty_paths()` | `794c4816a519...2df995` / `4f04a278f439...220c5` / `909d400c...` / `[]` |
| both locks read directly | see "Locks" |
| independent env table over all 64 chain-A and 32 PF2 `envs/*.env` files + the 7 level files (`scratchpad/r3b_check/env_table.py`) | 0 violations (rules in (c) below) |
| `git diff` of the 64 committed `chain/A/envs/*.env` against the regenerated ones | exactly 5 distinct added lines, no removed line: `KRABBY_SITE_CRITIC_OBS=1` x64 (every file), `KRABBY_SITE_SLACK_GEOM=corridor` / `_PROMOTE_RULE=loc` / `_LADDER=b4` x6 (p2a, p3a, p3b train + distill), `KRABBY_MAX_INIT_TERRAIN_LEVEL=9` x4 (p3a, p3b train + distill) |
| `cmp` of every PF2 env file (s1, c6x, p2a, p3a x 8 kinds + levels/) with chain A's | all byte-identical |
| `readout.acceptance_read(LN["acceptance_record"])` through `pilot2_lines.json` | status PASS, 8/8 PASS, `c3_t4_value` 0.9958617081156502, sha256 `5d6c8c78...` |
| spec_audit mutation harness, 14 mutations on scratch copies (`scratchpad/r3b_check/mutate.py`) | every mutation adds at least one targeted FAIL line (table below) |

## Item-by-item (task items 1-13)

1. **p2a overlay** carries `KRABBY_SITE_SLACK_GEOM: corridor`, `KRABBY_SITE_PROMOTE_RULE: loc`, `KRABBY_SITE_LADDER: b4`
   (spec diff; `A/envs/p2a.train.env` and `.distill.env`; `A/candidates.yaml`). `KRABBY_SITE_SLACK_HALFW` unset
   everywhere (product default 1.4 m = pilot-2). spec_audit has a positive check (line 47 of its output).
2. **`payload.training` `KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'`.** `pipeline.py` `Spec.overlay` (lines 221-231) applies
   `payload.training` only to `overlay_from` stages (p3a, p3b); a lineage stage's overlay is verbatim. Confirmed on gen
   output: `MAX_INIT=9` in p3a / p3b train + distill only, absent from s1..p2a and from every eval / row / level env, in
   A and PF2. spec_audit: `payload` = F19's + M1 appended; "no stage overlay sets M1"; p3a / p3b parse M1 to 9.
3. **`KRABBY_SITE_CRITIC_OBS: '1'`** on every stage train env (s1, c4, c5, c6, c6x, p2a, p3a, p3b: 16 files) and on every
   eval / row env the chain builds (8 stages x 6 = 48 files), in A and PF2. Mechanism verified: `run_phases.EVAL_CARRY`
   ends with `KRABBY_SITE_CRITIC_OBS` (line 225), `eval_env_for` applies `carry_overlay` filtered to EVAL_CARRY (line
   1435-1436), so the overlay's `'1'` overrides the `EVAL_CARRY_DEFAULTS` `"0"` (line 269).
4. **row_strip** on p2a / p3a / p3b = the 19 `site_keys.EVAL_STRIP_KEYS` in order (last four SLACK_GEOM, SLACK_HALFW,
   PROMOTE_RULE, MAX_INIT). `pipeline.graph_problems` (354-363) refuses any row_strip key outside `eval_strip_keys()`.
5. **p2a iters 8000; `site_extension` block absent.** The p2a notes, header notes and `base_spec.deltas` prose match Q1 a.
   Nothing executable reads `site_extension` (grep over tools/pipeline, chain/, scripts/: only `site_ext_trigger.py`,
   which is no longer called). `A/plan.json` p2a iters 8000.
6. **Carry prefix narrowing (CHARTER decision 4).** `gate_read.carry_problems` (214-216) matches `str.startswith`. The
   spec's list = the 3 non-SITE entries unchanged (`KRABBY_P2R_`, `KRABBY_SH_`, `KRABBY_SN_STAND_`) + the 19 strip keys
   (incl. `KRABBY_MAX_INIT_TERRAIN_LEVEL`, as CHARTER says "the 19 strip keys") + MIX, DIFF, LADDER = 25 entries, same in
   the preflight spec (COPY carries `carry_env`). Collisions: `KRABBY_SITE_SLACK` prefixes `_SLACK_GEOM` / `_SLACK_HALFW`,
   `KRABBY_SITE_PROMOTE` prefixes `_PROMOTE_RULE`; all are forbidden themselves, so the overlap changes nothing. I
   enumerated every `KRABBY_SITE_*` name under `parkour/` (py / sh / yaml / json): 22 names = the 21 forbidden ones +
   `KRABBY_SITE_CRITIC_OBS`. No real key is a `..._GEOMX`-style collision and no entry prefixes `KRABBY_SITE_CRITIC_OBS`
   (`CAM_SCALE` / `CRASH_N` diverge at the third letter). No pipeline-tool change (tools_sha moved only with the committed
   R2 tool edits).
7. **LADDER open item: resolved, no row_strip addition and no spec_audit deviation.** Read in gen: `composed_envs`
   (pipeline.py 433-451) builds the eval env with `eval_env_for(..., carry_overlay=ov)` and each row env as
   `{**ev, **manifest env block}`; the overlay reaches a row only through the EVAL_CARRY filter, which has no LADDER;
   F19's manifests carry no site key. Adding LADDER to row_strip would be refused by `graph_problems` anyway. Rule
   verified on every generated eval / row env of A and PF2: no `KRABBY_SITE_*` key other than `KRABBY_SITE_CRITIC_OBS=1`,
   no `KRABBY_MAX_INIT_TERRAIN_LEVEL`. spec_audit's row_strip pin stays `== eval_strip_keys()` (19), which is the plan's
   literal rule, so no deviation is recorded. Correct.
8. **spec_audit pins** (verified by diff against `r3b_pre/spec_audit.py` and by the mutation harness): strip 15 -> 19 with
   the last four = `step6_envs.STRIP_REV1`; p2a iters 8000; row_strip == eval_strip_keys(); forbidden list = F19's + 19 +
   {MIX, DIFF, LADDER} plus a semantic `carry_problems` check (CRITIC passes, 22 refused); site_extension -> "absent and
   site iters 8000"; `EVAL_ADD` gains `KRABBY_SITE_CRITIC_OBS: '1'`; row / eval env checks allow exactly CRITIC_OBS and
   refuse LADDER / M1 (`is_site_key`); positive checks on the three p2a keys, SLACK_HALFW unset, M1 '9' only via
   payload.training and parsed to 9 on p3a / p3b, CRITIC '1' on every stage overlay, every train / distill env, every
   eval / row env, and in the row-dry compositions.
9. **make_preflight.py**: `RUN = "PF2"`; stages copied verbatim (so the new keys carry) and `COPY` includes `payload`
   (so M1 reaches the preflight p3a); no site_extension handling needed (it never copied that block). `--check`
   byte-identical. Generated PF2: `plan.json` iters 50 x 4, `runs.PF2.iters_override 50`, `dry: true`, heads the queue
   will require 49 / 98 / 147 / 196 (spec_audit line), p3a.train.env MAX_INIT=9, p2a / p3a the three keys, CRITIC on all.
10. **Locks**: both written by `pipeline.py lock` at 17:18:05, `git_head_informational` 23e8d9e9, `code_sha`
    794c4816..., `eval_sha` 4f04a278..., `tools_sha` 909d400c..., `dirty_code_eval []`. Chain lock 157 files (pins
    `chain/A/*`, not PF/PF2); preflight lock 123 files (pins the 41 `chain/preflight/PF2/*` files and nothing under
    `PF/`). Verified by the tool's own guard: `check_A` / `check_PF2` (guard_problems, no disk) rc 0 and
    `preflight()` (guard_problems with disk) clean for both. Live code_sha / eval_sha unchanged.
11. **offline_checks.sh** runs on PF2 (`gen --run PF2`, `gen --check --run PF2`, `check --run PF2`), never names PF, and
    drops the two `site_ext_trigger.py` steps (they `KeyError` on the removed block; nothing is pre-registered for them
    under Q1 a). Ends `OFFLINE_CHECKS fail=0`. (`step_rc` is now unused; harmless.)
12. **acceptance.json** = `{"checks": {C1..C5, C6a, C6b, C7: "PASS"}, "c3_t4_value": 0.9958617081156502}`. Keys equal
    `readout.ACCEPTANCE_CHECKS` exactly (no bare "C6"); path equals `pilot2_lines.json` `acceptance_record`;
    `acceptance_read` -> PASS. The float recomputed from `results/replan/probe_slack_product.json` `t4_product`
    (41933 x 0.9976152433644146 + 44301 x 0.9963206248165956 + 39905 x 0.9935095852650044) / 126139 =
    0.9958617081156502 = R3's value (R3_AUDIT.md: 0.99586 pooled). >= 0.90, so T4's line stays 0.80.
13. **PF2 launch**: see below.

## (a)-(h)

- **(a)** Items 1-12 hold on the generated train / row envs of A and PF2 (env table, 0 violations; git diff of A/envs;
  cmp of PF2 vs A).
- **(b)** Against the committed (pre-edit) generated envs: s1 / c4 / c5 / c6 / c6x train + distill gain exactly
  `KRABBY_SITE_CRITIC_OBS=1`; p2a train + distill gain exactly the three keys + CRITIC; p3a / p3b train + distill gain
  the three keys + M1 + CRITIC. The three keys on p3a / p3b are inherited through `overlay_from: p2a`, which is what
  PLAN_rev1's p3a_p3b delta says ("site DR, the task terms, the three PLAN_rev1 keys and the critic group carry"); the
  task's "(b) p3a/p3b gain exactly MAX_INIT + CRITIC" is true relative to the site stage's overlay. spec_audit pins p3b's
  distill env = `envs/pilot2.train.env` (pilot + exactly the three keys) + v2 + site DR + CRITIC + M1.
- **(c)** Every eval / row env of A and PF2 (48 + 24 files) and every level file: no `KRABBY_SITE_*` key but
  `KRABBY_SITE_CRITIC_OBS=1`, no `KRABBY_MAX_INIT_TERRAIN_LEVEL`, `KRABBY_OMNI_OBS_LAYOUT=v2`, `KRABBY_OMNI_HIST_FRAMES=10`
  (the old ones carried v2 / 10 on all of them; the train / distill envs carry v2 and leave HIST to the default, as
  before). The five gate_row.sh TP_ROW_DRY compositions (A p2a field_hard@1, A p3b suite@1@L135, A c6x field_hard@1, PF2
  s1 side22@1, PF2 p2a field_hard@1) print `# stripped: none`, v2 and CRITIC=1, no other site key.
- **(d)** No hole, nothing needed refused: every real `KRABBY_SITE_*` key except CRITIC_OBS plus M1 is in the list;
  CRITIC_OBS (the one key that must carry) passes; the rows carry nothing else (gen filter + `site_key_refusals` +
  spec_audit's generated-env check). One consequence to know, not a defect: a `KRABBY_SITE_*` key invented after this
  edit would no longer be refused by Gate 0's list by name (spec_audit's `is_site_key` check on the generated envs and
  gen's strip-key refusal still cover it).
- **(e)** Mutation harness (scratch copies; `PYTHONPATH` as offline_checks; spec_audit without `--row-dry`). The
  baseline copy has one FAIL that is an artefact of the scratch path (the step-9 fill path `<run A>/gates/p3b.json`
  compares against the real campaign dir); every mutation below adds NEW targeted FAIL lines:

  | mutation | new FAIL lines (targeted pin among them) |
  |---|---|
  | drop CRITIC_OBS from the c5 overlay | 2: `c5: overlay = F19's + v2 + KRABBY_SITE_CRITIC_OBS=1 appended: {CRITIC: ('1', None)}`; gen drift |
  | `KRABBY_SITE_LADDER=b4` appended to `A/envs/p2a.field_hard.env` | 4: `envs/p2a.field_hard.env: no site key but CRITIC=1 (no LADDER, no M1); Gate-0 carry checks pass: ['KRABBY_SITE_LADDER', "carry env carries ['KRABBY_SITE_LADDER'] (forbidden on walker rows)"]`; the F19-delta line; PF2 byte-equality; gen drift |
  | site_extension block restored (from the pre-edit spec) | 2: `no site_extension block; the site stage trains 8000: {'site_extension': True, ...}`; gen drift |
  | p2a iters 11000 | 6: `p2a: iters 8000 = PLAN 8000, no extension`; the "site iters 8000" line; F19 field diff; preflight derivation / p2a iters; gen drift |
  | M1 added to the p2a overlay | 7: `no stage overlay sets KRABBY_MAX_INIT_TERRAIN_LEVEL: ['p2a']`; the p2a overlay / three-keys lines; preflight lines; gen drift |
  | p3b row_strip missing M1 | 2: `p3b: row_strip = site_keys.eval_strip_keys() (19, in order)`; gen drift |
  | `KRABBY_SITE_` prefix restored in forbidden_prefixes | 53: `carry_problems ... passes KRABBY_SITE_CRITIC_OBS: {'critic_prefixed_by': ['KRABBY_SITE_']}` + every eval / row env's Gate-0 carry line (`carry env carries ['KRABBY_SITE_CRITIC_OBS'] (forbidden on walker rows)`) + preflight carry_env |
  | `KRABBY_SITE_LADDER` dropped from the forbidden list | 5: `carry_problems ... refuses all 22 forbidden keys: {'refused': 21}`; the carry_env equality line; preflight lines; gen drift |
  | payload.training M1 '8' | 5: `top-level payload = F19's + ... '9': {M1: ('9', '8')}`; preflight payload / p3a overlay; gen drift |
  | M1 removed from `PF2/envs/p3a.train.env` | 2: `PF2 envs/p3a.*.env (8 files) = chain A's, byte for byte: ['p3a.train.env']`; PF2 gen drift |
  | CRITIC removed from `A/envs/s1.env` | 4: `envs/s1.env: no site key but KRABBY_SITE_CRITIC_OBS=1 ...` FAIL; F19-delta; PF2 byte-equality; gen drift |
  | preflight run back to PF (make_preflight RUN + spec block) | 5: `preflight block names ... run PF2`; `preflight run PF: dry, 50 iterations ...`; the audit then raises on `no run 'PF'` |
  | SLACK_HALFW '1.2' set on p2a | 7: `p2a: the three PLAN_rev1 keys present ...; SLACK_HALFW unset (1.4 m = pilot-2)`; overlay order; preflight lines; gen drift |
  | PROMOTE_RULE dropped from p2a | 7: the same two p2a lines; preflight lines; gen drift |

- **(f)** Both locks at code_sha 794c4816 / eval_sha 4f04a278, dirty [], HEAD 23e8d9e9; `check` and `preflight()`
  (guard_problems) clean; live code_sha / eval_sha equal the task's values; `dirty_paths()` [].
- **(g)** acceptance.json matches readout's schema and R3's values (item 12).
- **(h)** Try 2 was launched (LOG.md:41) as `pipeline.py run --spec chain/preflight/pipeline_preflight.yaml --run PF`
  (paths relative to the campaign dir). The queue (`pipeline.py _queue`, detached with `start_new_session`) starts each
  driver stage through `tools/launch_candidates.sh --reference-chain` (pipeline.py 752-756), which still carries the
  792c45fa fix (`--setenv=PYTHONPATH=$REPO_ROOT/parkour/parkour_tasks:$REPO_ROOT/parkour`; `git log` shows no change
  to the file since 792c45fa; the file is in both locks). The preflight spec runs 50 its per stage (iters_override 50;
  plan.json; `Spec.iters` -> {s1: 50, c6x: 50, p2a: 50, p3a: 50}) with the new knobs on p2a / p3a and M1 = 9 on p3a.

## PF2 launch (main's call; ~0.62 GPU-h; one Isaac process; NOT run here)

Identical to try 2 except the run name:

```
cd /home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-28_site_teacher
/home/nickmagus/krabby/isaac_venv/bin/python ../tools/pipeline/pipeline.py run --spec chain/preflight/pipeline_preflight.yaml --run PF2
```

(or, from the worktree root, the absolute-path form in R3B_SPEC.md; `Spec` resolves the path either way). `pipeline.py
run` has no dry mode; its refusal function `preflight(spec, "PF2")` was called directly here: clean, no queue running.
Queue log `chain/preflight/PF2/pipeline_queue.log`; status `pipeline.py status --spec <same> --run PF2`. PASS = heads
model_49 / 98 / 147 / 196, no DRIVER / GUARD / CRASH / INFRA / LIVE / INVALID halt, side22@1 and field_hard@1 rc 0, queue
PARKED on FAIL halts only. New in PF2 (PLAN_rev1 R3b): each resume and both `gate_row.sh` loads must accept the critic
record; a load failure unarms the group (blank knob, no code move).

## Non-blocking notes

1. The locks were written at R3b (needed for PF2's `run` guard); PLAN_rev1 R7 still re-locks after the M1 re-sort
   estimate. Any M1 cap / collapse-`after` delta is a spec edit -> spec_audit -> re-lock of both specs.
2. The forbidden list contains `KRABBY_MAX_INIT_TERRAIN_LEVEL` (the task text said "the 19 strip keys that start with
   KRABBY_SITE_", i.e. 18); the implementer followed CHARTER decision 4 ("the 19 strip keys"). It only refuses M1 on a
   walker row, which none carries. Consistent with CHARTER.
3. The critic group on the Omni-Walk driver stages and through the Walk -> Teacher resume has not trained on the GPU
   yet (R3's C2 dumps used the pre-R3b spec). PF2 is the first check of that path, as PLAN_rev1 R3b intends.
4. Scratch artefacts of this check: `/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/r3b_check/`
   (`offline_checks.log`, `mutate.log`, `env_table.py`, `mutate.py`, `preflight_dry.py`, `locks_and_sha.py`); the
   mutated copies were deleted.
