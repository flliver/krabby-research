# R7: the M1 spec delta and re-lock (CPU, 2026-10-30)

This applies the CHARTER 2026-10-30 R7 decision ("lower M1's cap to 3"; `results/stop1b/r6/r7_m1.md`): in the
step-8 chain spec, `payload.training.KRABBY_MAX_INIT_TERRAIN_LEVEL` goes `'9'` → `'3'`. `live.collapse` is unchanged.

CPU only: no Kit, no GPU, no `pipeline.py run` / `continue`, no git writes. Pre-edit copies and logs are in
`/tmp/claude-1000/-home-nickmagus-krabby-krabby-research/f57d7025-4aef-4989-b72c-be2878927e96/scratchpad/r7_pre/`
(`r7_chain.diff` holds the full unified diff; `offline_baseline.log` and `offline_final.log` are the offline-check logs).

**Result.** `offline_checks.sh` ends `OFFLINE_CHECKS fail=0` (SPEC_AUDIT PASS, 281 lines, 0 failing).
`pipeline.preflight(Spec('chain/pipeline_site.yaml'), 'A')` returns `[]`, and so does PF2's. Product code is
unchanged: code_sha `525161a7…`, eval_sha `4f04a278…`, dirty `[]`. **chain/preflight/ is untouched**: the preflight
spec, PF2's generated files and the preflight lock are byte-identical to HEAD.

## The preflight decision: pin the preflight spec's M1 to what PF2 ran

**The problem.** `make_preflight.py` copies the chain's `payload` block verbatim, so the preflight spec's p3a takes
the chain's M1. Left alone, the edit would have changed three things:
- the preflight spec;
- PF2's `envs/p3a.train.env` / `envs/p3a.distill.env` (`…=9` → `…=3`) and `plan.json`;
- the preflight lock.

PF2 already ran with M1 = 9, and those generated files (committed at 1bdd3c6e) are the record of what ran.
Regenerating them in place would make the record describe a run that never happened.

**Chosen: pin the historical value in the derivation.** `make_preflight.py` gains
`PF2_RAN = {"KRABBY_MAX_INIT_TERRAIN_LEVEL": "9"}`. `derive()` applies it to the copied `payload.training` in place,
so the key order is kept. It raises if the chain ever drops the key.

Consequences:
- The derived preflight spec is byte-identical to the R3b file (sha256 `cceac95b…`, unchanged), so `gen_PF2`
  rewrites nothing.
- `make_preflight --check`, `gen --check PF2`, `check PF2` and `pipeline.preflight(PF2)` all stay meaningful and
  clean.
- The preflight lock needs no re-lock. Its files are the preflight spec, PF2's run files and the TP tools, and none of
  them moved. `chain/make_preflight.py` and `chain/spec_audit.py` are not in either lock.

**spec_audit declares the difference and nothing else** (audit_preflight, check 6). New lines:
- `MP.PF2_RAN == {M1: '9'}`, the chain's value is `'3'` and the preflight's is `'9'`.
- The preflight `payload` equals the chain's except that M1 (key order equal).
- p3a's composed overlay equals the chain's plus M1 `'9'`. s1 / c6x / p2a stay strict equality.
- PF2 `envs/<sid>.*.env` equals chain A's byte for byte, except for files whose only difference is the single M1
  line, and those must be exactly `p3a.distill.env` and `p3a.train.env`.
- The levels files stay byte-equal.

**Mutation check** (in memory, nothing written; scratch `r7_mutation.py`):
- As-is: 0 failing.
- Chain M1 put back to `'9'`: 2 FAIL (the payload line and the R7 line).
- `PF2_RAN` dropped: 2 FAIL (the derivation-equals-file line and the R7 line).

**What it costs.**
1. **The 3 is not smoked on the GPU.** The preflight no longer reproduces the chain's p3a training env exactly: it
   differs in one declared value. M1 = 3 goes through the same parse (`parse_site_task_knobs`, which spec_audit checks
   parses to 3 on p3a / p3b) and the same draw (`randint(0, min(M1, 9) + 1)`) as the 9 PF2 ran. Only a smaller cap
   than the smoke is new. PLAN_rev1 R7 says the same thing: "a spec value, not code, so PF2 is not re-run".
2. **A future preflight run needs a deliberate change.** It must remove or update `PF2_RAN` together with
   `make_preflight.RUN`. The new spec_audit line fails if `PF2_RAN` and the chain disagree in any way other than as
   declared.

**Rejected alternatives:**
- *Regenerate PF2 in place.* This rewrites the record (above).
- *Skip `gen_PF2` / `check_PF2` in offline_checks.* That throws away the PF2 drift and guard checks, so it is less
  meaningful. It would also leave the preflight spec failing `make_preflight --check`.
- *A new PF run.* Ruled out by the task and by PLAN_rev1 R7.

## Changed files (all under `chain/`)

| File | +/- | What changed |
|---|---|---|
| `pipeline_site.yaml` | +17 / −7 | `payload.training.KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'` → `'3'`. Prose: the header `notes` reads "(M1: initial terrain levels U{0..3}; cap lowered 9 -> 3 at R7, CHARTER 2026-10-30)". `base_spec.deltas.p3a_p3b` now says "gains KRABBY_MAX_INIT_TERRAIN_LEVEL 3 (PLAN_rev1 M1, cap lowered from 9 at R7: results/stop1b/r6/r7_m1.md, CHARTER 2026-10-30 -- the pre-registered 0.2 margin rule fired on p3b at 9; …; live.collapse unchanged)". A comment above `preflight:` explains the PF2 pin. `preflight.covers` keeps "M1 … 9" with "(as run; the chain carries 3 since R7 …)". The `pin_blockers` R7 item is marked DONE 2026-10-30. |
| `spec_audit.py` | +54 / −11 | `MAX_INIT = {M1: "3"}`, `MAX_INIT_INT = 3`, `PF2_MAX_INIT = {M1: "9"}`. The "parses to 9" check becomes `== MAX_INIT_INT`. The messages that read '9' now carry the value. The docstring has an R7 paragraph. audit_preflight has the declared-difference lines above. |
| `make_preflight.py` | +12 / −1 | `PF2_RAN`, applied in `derive()`, plus docstring and comment. |
| `A/candidates.yaml`, `A/envs/p3{a,b}.{train,distill}.env`, `A/plan.json` | 9 lines | regenerated by `pipeline.py gen` (below) |
| `pipeline_site.lock.json` | re-written | `pipeline.py lock --spec chain/pipeline_site.yaml` |

Not touched:
- `chain/preflight/` in full: the spec, `PF2/` (tracked and untracked), `PF/` and the preflight lock. `git diff`
  over `chain/preflight` is empty.
- `chain/offline_checks.sh`.
- `thresholds_site_v1*.json`, `pilot2_lines.json`, `step8_early_lines.json`, `PLAN*.md`, `CHARTER.md`.
- All product code.

## Generated chain A vs HEAD (`git diff -U0 chain/A`, every changed line)

```
candidates.yaml (p3a chain, p3b chain):  KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'  ->  '3'      (x2)
envs/p3a.distill.env:                    KRABBY_MAX_INIT_TERRAIN_LEVEL=9     ->  =3
envs/p3a.train.env:                      KRABBY_MAX_INIT_TERRAIN_LEVEL=9     ->  =3
envs/p3b.distill.env:                    KRABBY_MAX_INIT_TERRAIN_LEVEL=9     ->  =3
envs/p3b.train.env:                      KRABBY_MAX_INIT_TERRAIN_LEVEL=9     ->  =3
plan.json  spec_sha256        046f807f…  ->  857bd33c09bfd9d651e35faab0d9a088a2d71a153ac39ca0b55e281b41f3e312
plan.json  p3a overlay_sha256 e4751657…  ->  34c7c5079d38036fd29b7c076a4a87eb52885de582aca1069367ce6806d23e9a
plan.json  p3b overlay_sha256 87733f44…  ->  64ed178e7d5684ebf1919a284c8d627ce50dd4509be621982b7803af9d6a16ba
```

Nothing else in the 73 generated files changed:
- p3a / p3b train and distill carry M1 3.
- No eval or row env carries M1 (spec_audit: "no site key but KRABBY_SITE_CRITIC_OBS=1 (no LADDER, no M1)", PASS on
  every one).
- The levels files are unchanged.
- No other stage moved.

The p3b training env is pilot-2's plus v2, site DR, CRITIC and `KRABBY_MAX_INIT_TERRAIN_LEVEL=3` only (PASS).

## Locks

| lock | sha256 before | sha256 after | files | code_sha | eval_sha | tools_sha | dirty |
|---|---|---|---|---|---|---|---|
| `chain/pipeline_site.lock.json` | `417e16f6aa2bb518092e0cfdfc6abba72deb6c983f9ec9215561cf204f82b980` | **`2bf81c478abea624cb5fd9d88d4fa7d524e68616fd8175540b9178a0889f18e8`** | 157 (same set) | `525161a7…` | `4f04a278…` | `909d400c…` | [] |
| `chain/preflight/pipeline_preflight.lock.json` | `3cab2b93b50961d858550a180d7e44d2a5b48bac4974ce2af87a6398c6bc46c7` | unchanged | 123 | `525161a7…` | `4f04a278…` | `909d400c…` | [] |

- **Chain lock: what moved.** Inside the chain lock only 7 file hashes moved: the spec, `A/candidates.yaml`, the four
  p3a / p3b train and distill envs, and `A/plan.json`. `git_head_informational` is now 557efc92.
- **Intermediate lock.** One lock (`f62131e1…`) was written mid-task and superseded after a prose-only rewrap of the
  spec. That rewrap left the parsed values equal, but the spec bytes changed. The table shows the final lock.
- **Spec hashes.** Spec sha256 `857bd33c09bfd9d651e35faab0d9a088a2d71a153ac39ca0b55e281b41f3e312`, preflight spec
  `cceac95b8d44790e59e86624b9088aa68b1215b2a880a6ee1d5e5b433d012c02` (unchanged).
- **Commit before the pin.** Both locks remain provisional until the step-8 pin. PF2's own pin was the R3b lock
  `405d3061…`, recorded in `PF2/pipeline_state.json`. The new lock records git HEAD 557efc92, but the edited files are
  uncommitted, so commit them before the pin.

## offline_checks.sh (final run) tail

```
== make_preflight rc=0 / gen_A rc=0 (73 files) / gen_PF2 rc=0 (41 files, all byte-equal) / make_preflight_check rc=0
== gen_check_A rc=0 / gen_check_PF2 rc=0 (byte-identical) / check_A rc=0 (check: clean) / check_PF2 rc=0 (check: clean)
  PASS p3a: M1 KRABBY_MAX_INIT_TERRAIN_LEVEL parses to 3 (R7); the site task knobs, B4 ladder and critic group carry from the site stage
  PASS p3b: M1 KRABBY_MAX_INIT_TERRAIN_LEVEL parses to 3 (R7); ...
  PASS R7: make_preflight.PF2_RAN = {KRABBY_MAX_INIT_TERRAIN_LEVEL: '9'} (what PF2 ran); chain payload.training M1 '3', preflight's '9'
  PASS preflight top-level `payload` = the chain's except payload.training M1 '9' (PF2_RAN, key order kept)
  PASS preflight p3a: composed training overlay = the chain's except M1 '9' (PF2_RAN; chain '3')
  PASS PF2 envs/p3a.*.env (8 files) = chain A's, byte for byte except the M1 line of the train / distill env (PF2 ran 9, chain 3)
  PASS PF2: the only env files that differ from chain A's are p3a's train / distill env, by the M1 line (R7)
  PASS row dry A:p3b suite@1: gate_row.sh TP_ROW_DRY=1 rc 0, composed env v2 + KRABBY_SITE_CRITIC_OBS=1, no other site key ..., payload level 135
  PASS row dry PF2:p2a: harness command names field_hard__omni es1
SPEC_AUDIT PASS (281 lines, 0 failing)
== audit rc=0
OFFLINE_CHECKS fail=0
```

The baseline before any edit, `offline_checks.sh --no-gen`, was also fail=0 (279 lines).

## pipeline.preflight

`pipeline.preflight(Spec('chain/pipeline_site.yaml'), 'A')` returns **`[]`**. That covers placeholders, graph,
`gen --check` and the full `guard_problems` (lock, code_sha / eval_sha, dirty tree, every locked file, the external
stack, disk). `pipeline.preflight(Spec('chain/preflight/pipeline_preflight.yaml'), 'PF2')` also returns `[]`.
Neither is a launch.

## code_sha / eval_sha at the end

`run_candidates.code_sha()` = `525161a72c9b749f603873bd74a978ec240f13b977d3a30c5f5245a5f650b7cf` and `eval_sha()` =
`4f04a278f439078dbf6a6fe8abe67dbbecce1e841d552ff5300f588dfad220c5`. Both are unchanged; `dirty_paths()` is `[]`.
