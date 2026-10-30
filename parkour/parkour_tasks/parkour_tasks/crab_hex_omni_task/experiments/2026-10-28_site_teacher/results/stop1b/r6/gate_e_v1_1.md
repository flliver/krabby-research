# Gate e: relative lines only (thresholds v1.1)

CHARTER 2026-10-30, "STOP 1b decisions (user, all four recommended options)", decision 1. This reopens PLAN settled 9.
CPU only, 0 GPU-h. No product code changed: `code_sha` 525161a7… and `eval_sha` 4f04a278… are the same before and
after this work.

## 1. The file

`thresholds_site_v1_1.json` is built by `scripts/make_thresholds_v1_1.py`. It is not typed by hand. The script
refuses to build unless v1's sha256 is the frozen `98f2ea0a…f612`.

| | v1 (frozen at STOP 0) | v1.1 |
|---|---|---|
| sha256 | `98f2ea0ac0cd42e53e3ead95becef71dc3715216ae0b29f4f3e1478a3007f612` (unchanged) | `dcb068d558f5f4f22fcd17841fa86b662e96b15a96cbb6f60b3edd228e2dd95b` |
| `gate_e.abs_line` | 0.1 | **null (dropped)** |
| `gate_e.crash_n` / `crash_floor` / `se_mult` / `falls_floor` | 50.0 / 0.04 / 2.0 / 0.05 | same |
| every other key, `version` and `frozen_at` included | — | v1's values |
| `provenance` (top level; readout ignores it) | — | the CHARTER entry and decision text, v1's path / sha256 / version / frozen_at, the diff, the builder |

**Key-by-key diff proof.** `make_thresholds_v1_1.py --check` walks every leaf of v1 (411 leaves; dicts by key, lists
element-wise, types strict) against v1.1 with `provenance` set aside. The diff is exactly:

```
[{"path": ["gate_e", "abs_line"], "op": "changed", "v1": 0.1, "v1_1": null}]
```

The check also confirms three more things:
- v1.1 matches `build(v1)` byte for byte;
- `provenance.diff_v1_to_v1_1` matches the diff the check computes;
- `provenance.derived_from.sha256` is v1's sha256.

The record is `thresholds_v1_v1_1_diff.json`, in this directory.

**Why null and not a deleted key.** `gate_e` reads `g["abs_line"]` strictly. A file that has simply lost the key
returns INCOMPLETE (a KeyError, through `guarded`). It does not silently drop the line. Only an explicit null drops it.

## 2. The read-out change (`scripts/readout.py`, the narrowest change)

- **Default file.** `THRESHOLDS` is now `thresholds_site_v1_1.json`. The new `THRESHOLDS_V1` points at the frozen
  file, and `--thresholds …/thresholds_site_v1.json` still reads v1 exactly as before.
- **`gate_e`.** It builds the absolute condition only when `abs_line` is not null. When the line is dropped, the output
  gains one field, `"absolute_line": "dropped (…)"`. On v1 the output is unchanged: the same three conditions in the
  same order, and no new field.
- **Step-9 decision table.** No code implements it. `gates_mode` and `replication_mode` report `gate_e`'s status, and
  PLAN's "e fails" row is read off that status. So with the v1.1 default, "e fails" now means a relative line failed,
  for seed A (`--gates es12`) and for seed B (`--replication`).
- **Side effect on other modes.** Every other mode that loads the default (STOP 0, STOP 1, STOP 1b's `names`) now
  records v1.1's path and sha256 in `roots`. Every value those modes read is identical to v1's (§1).
- **Generator untouched.** `make_thresholds.py` still writes v1 (its `OUT_DEFAULT`).

## 3. Pilot-2 vs T*, es1, under v1 and v1.1

`scripts/gate_e_v1_1_read.py` produces `gate_e_v1_1.json`. The arms match the critique's:
- `new` = SITE7b_pilot2 `model_27991.pt`, stamp `2026-10-30_02-34-47`;
- `tstar` = SITE9_tstar `model_25992.pt`, stamp `2026-10-30_00-43-01`;
- rows root `parkour/outputs/site_teacher/rows/lr`.

Each thresholds file is loaded as it is. Only `names` and `ckpts` are overridden.

**es2 is not yet on disk** for either arm. It is queued in `queue_r6_checks.sh` (K.p2.blockers.es2 /
K.ts.blockers.es2). This read is therefore es1 only, n = 95 after the five step-0 deaths (13, 22, 27, 28, 78) are left
out.

| | pilot-2 | T* | diff | SE | line (T* + max(floor, 2·SE)) | margin | v1 | **v1.1** |
|---|---|---|---|---|---|---|---|---|
| crash-episode rate | 0.9263 | 0.9053 | +0.0211 | 0.0209 | 0.9471 (2·SE 0.0419 > 0.04) | 0.0208 | PASS | **PASS** |
| crash ≤ 0.10 (absolute) | 0.9263 | — | — | — | 0.10 | −0.83 | FAIL | **dropped** |
| falls | 0.2421 | 0.1579 | +0.0842 | 0.0573 | 0.2724 (2·SE 0.1145 > 0.05) | 0.0303 | PASS | **PASS** |
| **verdict** | | | | | | | **FAIL** | **PASS** |

- **Same numbers.** The v1 and v1.1 reads carry identical crash, falls, step-0 and report-only numbers. The only
  difference is the dropped condition.
- **Critique reproduced.** The v1 read matches the critique's recorded `gate_e_pilot2_es1` to 1e-12 on a, b, diff and
  SE, with the same conditions and status (`matches_critique_es1: true`).
- **Report only.** The crash rate is 0.926 at 100, 250 and 500 N alike.

## 4. What still binds (MEMO_CRITIQUE §2.3)

**The falls line is the live one.**
- At es1 it passes only through 2·SE. The 0.05 floor alone (line 0.208) fails it: +0.084 against +0.05.
- Gate e reads es1–2 pooled (`ess=(1, 2)`). If es2 repeats es1, SE falls to about 0.057 / √2 ≈ 0.040. 2·SE is then
  about 0.081, below the +0.084 rise, which is a FAIL.
- The break-even is SE < 0.0421 at a +0.084 rise.

**The crash line has more room.** The crash diff of +0.021 passes even at the 0.04 floor.

**When es2 lands.** Re-run `gate_e_v1_1_read.py`. It picks up every seed at which both arms resolve OK and reads
es1–2 pooled. That pooled read is the one the step-9 rule would use.

Critique issues 2.4 (the 3000-iteration null re-pin) and 2.7 (the null is tautological about skill gain) are about
decision 4's early read. This deliverable does not change them.

## 5. Tests (`tests/unit/test_site_teacher_tools.py`; outside code_sha; 71 / 71 pass)

- **`test_thresholds_v1_stays_byte_identical_and_v1_1_differs_only_in_gate_e_abs_line`** checks that:
  - v1's sha256 is the frozen one;
  - `THRESHOLDS` is v1.1 and `THRESHOLDS_V1` is v1;
  - `--check` is OK;
  - the leaf diff is exactly the one line;
  - the gate-e relative lines and `crash_n` are equal in both files;
  - moving any other leaf would show up in the diff.
- **`test_gate_e_v1_1_passes_a_case_v1_fails_only_on_the_absolute_line`**: both arms crash in 50 %. Under v1 the
  conditions are {rel crash PASS, abs FAIL, falls PASS}, so the gate FAILs. Under v1.1 they are {rel crash PASS,
  falls PASS}, so it PASSes, with identical numbers.
- **`test_gate_e_v1_1_still_fails_on_either_relative_line`**: two cases, both FAIL under v1.1:
  - crash 0.50 vs 0.20;
  - falls 0.30 vs 0.00.
- **`test_gate_e_absent_abs_line_key_is_not_a_silent_drop`**: a missing key gives INCOMPLETE, not PASS.
