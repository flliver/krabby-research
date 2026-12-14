# Bake plan: H19 (`A15+B_hw1124`) as the omni policy of record

**Status: APPROVED 2026-11-30 (Nick "Yes, bake") and DONE in local commit B (CHARTER "BAKE DONE"); nothing is pushed.** PLAN step 10. Nick answered "1" (REPORT §7: measure, then
bake); the measurement is done (REPORT §3, students on terrain: PICK non-inferior to C1S by +0.25 to +0.28). Nothing
is baked, pushed or written into `policy/` yet; branch `robot-stand-network-retrain`, local commits only.

- **Template:** the F19 bake (a from-scratch lineage: its own `f19_*` stage dirs, the previous W lineage moved to
  `superseded` with its files kept) for the shape, and the rough-terrain bake
  (`experiments/2026-11-10_rough_terrain/BAKE_PLAN.md`, commits A + B) for the steps.
- **Pairing (CPU, re-checked at bake time):** SN and SH carry TDR's estimator bit for bit (the same check that
  refused SH_RT beside TDR, CHARTER 18:24) and name TDR as their walker; SH's warm start is SN `e27177dd`; PICK's
  teacher weights equal TDR's.
- **Baseline (2026-11-29 21:4x, read-only):** `bundle_policy.py --check`: 11 stages (1 cited, not bundled:
  `rt_12_student`) + stand network `rt_stand_net` (+ warm-start ancestor) + 18 kept superseded files, current
  `rt_11_p3b_rough`: OK.

## 1. What goes in

All sources are H19 run files, sha256 re-hashed 2026-11-29; every run dir is in this worktree only today (link count
1). TDR is the walker of record, not T*: the stand nets carry TDR's frozen estimator.

| Role | New dir (proposed) | File | sha8 | Size | How |
|---|---|---|---|---|---|
| s1 | `h19_1_s1/` | `model_5999.pt` | `4a552670` | 12.6 MB | bundled |
| c4 | `h19_2_c4/` | `model_7498.pt` | `d9ea6b94` | 12.6 MB | bundled |
| c5 | `h19_3_c5/` | `model_8997.pt` | `2fb3698d` | 12.6 MB | bundled |
| c6 | `h19_4_c6/` | `model_10996.pt` | `850fd6b5` | 12.6 MB | bundled |
| c6x (clock-free) | `h19_5_c6x_clockfree/` | `model_14995.pt` | `bcc70718` | 12.6 MB | bundled |
| p2a (field) | `h19_6_p2a_field/` | `model_19994.pt` | `8b88c5a6` | 12.6 MB | bundled |
| p3a (payload 90) | `h19_7_p3a_payload90/` | `model_22993.pt` | `20045081` | 12.6 MB | bundled |
| p3b (payload 180) | `h19_8_p3b_payload180/` | `model_25992.pt` | `aec2abd9` | 12.6 MB | bundled |
| T* = p3c (payload 270) | `h19_9_p3c_payload270/` | `model_28991.pt` | `108a36f4` | 12.6 MB | bundled |
| **Walker of record, TDR** | `h19_10_p3c_rodspeed_dr/` | `model_31990.pt` | `a3b201c1` | 12.6 MB | bundled |
| **Depth student, PICK** | `h19_11_student/` | `policy.onnx`, `depth_latest.onnx`, `omni_student_io.json` | at step 3 | ~37 MB | exports bundled |
| | | `model_35000.pt` | `8327babd` | 122 MB | cited by sha (over the 100 MiB guard, like C1S) |
| **Stand net, SH** | `h19_stand_net/` | `model_5000.pt` | `3cdde4bf` | 6.1 MB | bundled |
| SH's warm-start ancestor, SN | `h19_stand_net/` | `model_4000.pt` | `e27177dd` | 6.1 MB | bundled |

- **New blobs:** about 175 MB (`policy/` 346 MB → ~520 MB), larger than the rough-terrain bake's 61.5 MB because a
  whole lineage moves in, as at F19. The alternative is in §3 item 1.
- **Nothing is deleted.** The record's lineage leaves `stages:` and goes to `superseded` with every file kept in
  place (§3 item 2).

## 2. What changes for play / eval / deploy

1. **The plant.** The manifest's `plant:` moves from `A15+B` to `A15+B_hw1124`. Every row of the new nets carries
   the record's 27-key env with `KRABBY_PLANT=A15+B_hw1124` plus 4 plant keys (`KRABBY_LEG_GEOMETRY=hw_2026_11_24`,
   `KRABBY_HIP_ACTUATOR=yh8_500`, `KRABBY_HEX_SPAWN_Z=0.940`, `KRABBY_HEX_USD_PATH` = the hw1124 variant USD):
   31 keys (REFS_HW_a3b201c1 suite@1; checked against REFS_RT_6d1f29be's, only those 5 differ). Play / eval passes `--plant A15+B_hw1124`; the keys are
   never exported globally. The `assets` block names the variant USD with its sha256.
2. **The rest of the contract is the record's:** CLOCK_HIDE=1, STD_PARAM soft, INIT_STD 0.8, the 0.35:0.35:0.25
   ellipse, deadband 0.25 on the stand net; the student runner's `clip_actions=1.0`.
3. **The student's deploy.** The ONNX pair is exported on the CPU (step 3); `omni_student_io.json` is expected to
   equal the record's byte for byte (unchanged obs contract), and step 3 checks it. A Jetson host swaps the two ONNX
   files.
4. **This plant exists only on this branch.** The bake commits touch neither the code nor the eval hash nor the
   Task 4 lock (step 9 proves it). Merging the branch is NOT part of the bake: it needs your call on the default
   plant's mass (194 lb here, 350 lb on main and robot-stand) and a Task 4 relock.

## 3. Defaults the approval covers

1. **Bundle every H19 stage** (the F19 precedent: `stages:` is the lineage of `current`). Alternative on your word:
   bundle TDR, the student exports and the stand nets only (~55 MB) and cite s1 .. p3c by sha (`bundled: false`).
2. **Names.** The dirs in §1. `current` = `h19_10_p3c_rodspeed_dr`; `heads`: phase1 `h19_5_c6x_clockfree`, phase2
   `h19_6_p2a_field`, payload `h19_10_p3c_rodspeed_dr`, student `h19_11_student`, stand `h19_stand_net`. New
   `superseded` entries, each moved verbatim from the current manifest with its files kept: `F19_RT` (the walker
   lineage f19_1 .. f19_8 + rsd_9 + rt_11), `RT_student` (rt_12_student), `SH_RT` and `SN_RT` (rt_stand_net).
3. **Protect the worktree-only runs.** Hardlink-copy the 10 walker run dirs, the student run dir (4.4 GB) and the SN
   / SH run dirs into the main checkout's `parkour/logs/rsl_rl/` and stand outputs; one filesystem, so no extra
   disk. Re-hash; link counts become 2.
4. **Two local commits, never pushed, every file staged by name.** Commit A, the record: the untracked H19 result
   files (`H19/`, `results/H19/`, `envs/`, the two thresholds files), the CHARTER, REPORT and this plan. Commit B, the
   bake: the manifest, the regenerated policy README, the new policy files, the rewritten
   `tests/unit/test_policy_of_record_omni.py`, the living docs (root README, `docs/FOLDER_LAYOUT.md`, `GLOSSARY.md`,
   `JETSON_DEPLOYMENT.md`, `RUNTIME_ARCHITECTURE.md`, the omni README) and the CHARTER "BAKE DONE" entry.
5. **Disclosures the manifest carries:** one training seed; force-free sim (rods 4-16 × rated, no force-aware
   training until MEAS f1); G1 FAIL-REGRESSION accepted (side / diag / turn tracking 2.5-7 % slower than T*); empty
   RT pick pool (no RT walker, cause undetermined); the stand reader-key fix and re-read (de0f0ab3); body-height
   controls knife-edge on 3 of 4 cells; thresholds v1.2 calibrated on the legacy plant; camera use untested; the
   zero-shot comparison and the student terrain read (REPORT §3).
6. **Sample videos after the bake** (memory: bake sample videos): walker + stand mixes on two field terrains and a
   60 s student clip, through the memory-safe recorders only (`sh_record_video.sh`, `play_stream_video.py`, systemd
   MemoryMax), ~1 GPU-h, phone copies sent to you.
7. **Not included unless you ask:** the merge, a push or PR, a local tag, Walk-Play rows beyond REFS.

## 4. Steps and checks

Execution as at the rough-terrain bake: the main session builds and commits; two independent verifiers check the
staged diff. No step runs the GPU except 11.

1. **Baseline.** Done (above). Record the whole unit suite's failure set. **[main · opus·medium]**
2. **Hardlink copy** (§3 item 3); re-hash in the main checkout, link count 2. **[main · opus·medium]**
3. **ONNX export of PICK** (CPU; the record's `p2_onnx.py` path re-pointed at `results/H19/p2/main/sel.json`, into
   `outputs/omni_plan/hw1124_H19/onnx/PICK_8327babd/`, never `policy/`): parity <= 1e-4 on actions and latents;
   `omni_student_io.json` equal to `rt_12_student`'s. A miss stops the bake and comes back to you. **[main ·
   opus·medium]**
4. **Pairing checks** (CPU): SN / SH estimator == TDR's; SH warm start == SN; PICK's teacher weights == TDR's. A miss
   stops the bake. **[main · opus·medium]**
5. **Commit A** (§3 item 4). `git status` then shows only lock files; `test_experiment_layout.py` passes.
   **[main · opus·medium]**
6. **Manifest edits**: the 2026-11 BAKE header, `plant`, `assets`, `current` / `heads` / `baked` / `recipe`, the 11
   new stage blocks (overlay deltas, env files, run records, gates from `H19/gates/`, `results/H19/rsd/g1.json`,
   `results/H19/p2/`), the stand block (`walker_spec.json`, made `$REPO`-relative), the four `superseded` entries
   (moved verbatim, checked by diff), the §2 contract text and the disclosures. **[main · opus·high — the record
   every later campaign reads]**
7. **`bundle_policy.py --sync`, then `--check`.** Expected: 11 stages (1 cited, not bundled: `h19_11_student`) +
   stand network `h19_stand_net` (+ warm-start ancestor `model_4000.pt`) + the kept superseded files (today's 18 plus the record's
   own, each present at its sha), current `h19_10_p3c_rodspeed_dr`: OK. No `*.pt` in `h19_11_student/`. **[main · opus·medium]**
8. **Rewrite the policy tests**, every current check keeping a live or a superseded counterpart; run the policy,
   campaign, layout, stand and student suites, then the whole unit suite (failure set = step 1's), then the
   CI-faithful simulation before anything is called green. **[main · opus·medium]**
9. **Prove nothing pinned moved:** no staged path is in `pipeline.lock.json`; commit B's code / eval pathspec diffs
   are empty. **[main · opus·medium]**
10. **Verify, then commit B.** Two independent verifiers on the staged diff against this plan (shas, sizes, pairing,
    the superseded moves, the disclosures, the expected `--check` line). Then CHARTER "BAKE DONE", the REPORT status
    line, memory; commit B, local only; notify. **[2 × sonnet·high, fresh contexts — checklist verification with
    exact expected values; main commits]**
11. **Sample videos** (§3 item 6); phone copies sent. **[main · opus·medium; GPU ~1 h]**
