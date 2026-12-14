# hw1124 full retrain — CHARTER

Campaign: retrain the omni policy-of-record lineage from scratch on plant `A15+B_hw1124` (PLAN.md, audited in 4
passes, see AUDIT.md). Nick, 2026-11-25: "lets run a from scratch re-train, the full pipeline on the new geometry";
plan approved to execute 2026-11-26 ("Go").

## Pins (pre-registration, before any number)

- Branch `robot-stand-network-retrain` (keen-bhaskara worktree), base HEAD bf81842e. Local commits only.
- Plant `A15+B_hw1124` = `KRABBY_LEG_GEOMETRY=hw_2026_11_24`, `KRABBY_HIP_ACTUATOR=yh8_500`,
  `KRABBY_HEX_SPAWN_Z=0.940`.
  - USD `assets/variants/crab_simple__splay15_axis2p5in_body194lb_hw1124.usda` (sha256 a5d29d5d…).
  - Facts `2026-10-13_stand_height/facts_hw1124.json` (sha256 1115a94f… at pre-registration; c5e08cb3… after the
    2026-11-26 integration step added the derived hw blocks, `frozen` byte-identical): settled 0.9134 m, stand range
    0.602–1.289 m, hw table-top training range [0.635, 0.655] m.
- Recipe of record: Task 4 `pipeline.yaml` (sha256 2395be14…; lock dab9a8c5…), thresholds v1.2 (969b2988…). Then the
  RSD TDR recipe, the RT recipe (`thresholds_rough_v1.json` ce45e01b… is the LEGACY freeze; this run re-freezes
  from its own TDR), the P2 student and the SN_RT / SH_RT stand recipe.
- Seed 19 throughout (walker 19 / DAgger 19). Run id `H19`.

## Decisions

- D1 Plant `A15+B_hw1124` (Nick, 2026-11-24).
- D2 Force-free sim; rod loads are reported, not gated (Nick, 2026-11-24).
- D3 No merge, push, delete, bake or `policy/` write without Nick's yes. One Isaac process at a time; MemoryMax caps;
  never `play.py --video`.
- D4 Standing rule: approved campaigns run without asking; STOP points are decide-record-notify; never idle the GPU on
  a pending decision.
- Nick's answers during the audit (2026-11-25, all as recommended):
  - D5 The apex reward's ground offset becomes plant-derived (≈ −0.90 on hw1124; legacy −1.05 bit-identical).
  - D6 The p3a stable-at-L h_meas line moves from 0.85 to 0.733 m.
  - D7 The lazy TCTL arm runs when RSD G1 calls it due.
  - D8 The stand controls Z1 and A-mask s17 fall to their floor terms.
  - D9 0.733 applies wherever that line is read (Task 4 p3a–p3c, RSD G1 S/N, the student prescreen).
  - D10 The RT pick uses slopes / ledge_down at their re-frozen bands.
  - D11 An RT G FAIL falls back to TDR as the teacher for the student and stands.
  - D12 No ground-start port.
  - D13 RSD G1's top nominal cell is T*'s own max-stable level; T* stable below 90 kg → stop and ask.
  - D14 An empty RT pick pool falls back to TDR.
  - D15 The fallback student uses the record's TDR-student recipe (TDR's own stage env, field terrain).
- Nick's answers during prep (2026-11-26, both as recommended):
  - D16 The dry pass is split: Task 4's walker dry (~5–6 h) before stage 1; once T* exists, a short post-T* dry
    (~6–8 h: one row per family, every branch forced, reader verdicts injected) before stage 2. Full post-T* rows
    were measured at ~25 h (the readers check episode counts), so reader verdicts on full row counts are first seen
    in the real run.
  - D17 On hw1124, K3 gates the table top the stand net trains on (0.635 m); the 0.6985 / 0.762 m cells run and are
    reported, not gated. The hw table-top training range is restore-bound at [0.635, 0.655] m (belly 0.755 m at the
    0.9134 m settle).
- Executor's post-audit edit (disclosed in AUDIT.md): the RT HALT_R auto-accept covers only the lines the record
  overruled (track_err, yaw); any other R line stops and asks.

## HALT log

- 2026-11-27 13:58 p3b GUARD (halt p3b.1): free disk 138 GB < the queue's 150 GB floor, raised at the gate step after
  p3b's rows finished (p3b level curve stable to 180 kg, 225 kg failed field_light completion). Not a capability read;
  the PLAN Rule is fix + `--retry`. The fix needs deletes (D3), so it waits on Nick. Measured: this run's payload
  level rows use ~26 GB raw per stage (H19 raw npz 46 GB so far); quick candidates are the Kit DerivedDataCache
  (20 GB, regenerates; Isaac idle) and the walker dry pass's raw episode npz (25.8 GB outputs + 4.8 GB gait_eval;
  dry verdicts already recorded in dry/gates and above). GPU idle from 13:58 until the answer.
  Resolved 14:47 (Nick: "Yes" to freeing ~51 GB): Kit DDC contents cleared (20 GB; Isaac idle) and the dry pass's
  raw/episode_*.npz deleted (35,800 files, 30.6 GB, 70 raw dirs marked RAW_DELETED_2026-11-27.txt; metrics json,
  run_meta and stamps kept; log `parkour/outputs/_cleanup/2026-11-27_hw1124_dry_raw/`). Free disk 189 GB.
  `continue --retry p3b`; the queue re-entered at p3b's gate. GPU idle 0.8 h. The post-T* stages will need more
  room: a playbook inventory (keep rules, independent verify, Nick confirms counts) is due before stage 2.

## DATA log

- 2026-11-26 12:18 Lock 3394a0b4 (259 files; code_sha 84c0272b, eval_sha 04bbbfe0, clean tree). Walker dry pass
  (`pipeline.py run --run dry`, 20 its per stage, seeds 19/19) started; build host told the GPU is busy ~4 days.
- 2026-11-26 12:19 First training process (dry s1) realized_plant: A15+B_hw1124 / hw_2026_11_24 / yh8_500 / spawn
  0.940, hw1124 USD; parkour_tasks and parkour_isaaclab imported from this worktree (launcher fix works).
  Follow-up (pinned files, so after T*, before the post-T* dry): the stamp's `scripts` root reports the first portion
  of the `scripts` namespace package, which is Isaac's extscache, not the repo's parkour/scripts; make the helper
  report the repo portion and the dry check (A) judge it, or check A fails loudly on every stamp.
- 2026-11-26 18:18 Walker dry pass done (6.0 h): all 9 stages launched and read on hw1124 (gate0 empty, amended
  thresholds); 20-it stand-ins HALT their floors as expected (accepted, dry only). Found a port bug: the paired
  0-kg check reads its R / 99 % guard table from <spec dir>/threshold_inputs.yaml, absent in this dir, so every
  head failed closed ("no 99 % guard entry") -- the real run would have pinned T* to an accepted p3a. Fixed by
  copying Task 4's threshold_inputs.yaml byte-identical (1da50621); CPU re-read reads the R margins. Relock
  f21567cb (261 files).
- 2026-11-26 18:20 Real run H19 started (`pipeline.py run --run H19`).
- 2026-11-26 ~18:45 Early per-term read, s1 its ~980-1080 vs F19 s1: apex income 0.233 (F19 0.200; under the old
  −1.05 offset it would sit near 0, so D5 delivers), clock schedule 0.42 (0.35), track lin 0.21 / ang 0.55 at its
  0-100 (0.16 / 0.43), longer episodes (875 vs 762 at its 0-100). penalty_foot_idle_when_forward ≈ 5× F19's
  (−0.66 vs −0.12; −4.0 vs −0.6 at the start): contact-count only, no geometry constant -- a gait difference on the
  measured leg, recorded, not acted on. Dead-walker window passed (track ratio ≈ 0.70 at ~2600 its vs 0.35).
- 2026-11-26 20:49 s1 gate PASS (P1 early read): survival 1.0 fwd/side/back; tracking ratio fwd 0.950 / side
  0.896 / back 0.953 (F19 0.880 / 0.862 / 0.904; line 0.50); side22 FAST/FAST; no live collapse. s1 took 2.48 h
  (F19 2.48 h). c4 started.
- 2026-11-27 01:31 c4 / c5 / c6 / c6x all gate PASS, no halt lines, no watch flags; survival 1.0 in every trained
  category; worst tracking ratio per stage (line 0.50): c4 0.859, c5 0.842, c6 0.887, c6x 0.953; side22 FAST/FAST
  throughout; no live collapse. Heads c4 model_7498, c5 model_8997, c6 model_10996, c6x model_14995 (sha256
  bcc70718…). Stage times c4 0.77 h, c5 0.77 h, c6 1.04 h, c6x 2.11 h. p2a started.
- 2026-11-27 05:51 p2a gate PASS, no halt lines, no watch flags: field_hard completion 0.8225 pooled es1-4 (n = 400;
  per seed 0.87 / 0.85 / 0.83 / 0.74; line 0.635; F19 p2a 0.7725); floors survival 1.0 in all four directions on
  both env seeds, ratios 0.91–1.01 (line 0.70); side22 FAST/FAST. Head model_19994 (sha256 8b88c5a6…). p2a took
  4.33 h. p3a started.
- 2026-11-27 09:56 p3a gate PASS, no halt lines, no watch flags. Payload curve stable at 0 / 45 / 90 / 135 / 180 kg,
  not at 225 kg (max stable 180; F19 p3a was stable at 90 and HALTed on the 0-kg check). Paired 0-kg check PASS
  (largest margin used 0.62, line 1.0; F19 2.71). Walker floors: survival 1.0 everywhere, ratios 0.98–1.05; side22
  FAST/FAST. Median h_meas 0.93–0.97 m at every level (suite and field_light, both env seeds), so the 0.733 m line
  (D6) was not the binding one here; the old 0.85 m line would also have held. Force-free sim (D2): 180 kg on a
  159 kg robot is a sim capability, not a hardware claim; rod loads go in the REPORT. Head model_22993 (sha256
  20045081…). p3a took 4.08 h. p3b started.
- 2026-11-27 14:47 p3b gate PASS (after the GUARD retry), no halt lines, no watch flags: stable to 180 kg, 225 kg not
  stable (field_light completion); F19 p3b reached 135 kg (CEILING watch). Paired 0-kg check PASS (largest margin used
  0.52; F19 0.66). Walker ratios 0.94–1.05. Head model_25992 (sha256 aec2abd9…). p3b took 4.05 h plus 0.8 h parked on
  the disk guard. p3c launched.
- 2026-11-27 17:04 Disk cleanup before stage 2 (playbook: opus inventory → fable verify, 0 exclusions → Nick confirms;
  Nick: "Free the space", then "Both"). Deleted closed-campaign raw/episode_*.npz under the main checkout's
  parkour/outputs: the fault-injection sweep's (147,696 files, 140.6 GB, 328 raw dirs; the raw behind the policy of
  record's c1 / C1S fault sweep, whose read.json / verdicts / REPORT and per-episode metrics are kept, so a new
  statistic on it needs ~24 GPU-h of re-runs), plus the dr_stress sweep cells (87.1 GB; hw1124 runs no rsd_gate
  replay / g2, so only the closed RSD campaign's replay and re-read tools lose input) and the site_teacher
  SITE6_tstar / SITE7_pilot / SITE9_new rows (26.6 GB; SITE9_tstar kept for RT validate_site): 111,600 files, 113.7 GB,
  275 raw dirs. 0 refused (guarded: path shape, single-link, size / mtime / inode vs the frozen manifest, stamp
  untouched 72 h); metrics json, run_meta, stamps and raw/ dirs kept, each marked RAW_DELETED_2026-11-27.txt. Free
  disk 173 → 411 GiB (185.7 → 440.5 GB). Log `parkour/outputs/_cleanup/2026-11-27_outputs_raw/` (main checkout).
  The B3 group (plant-mass-500n-hip worktree, 6.7 GB) was not deleted.
- 2026-11-27 19:12 p3c gate PASS, no halt lines, no watch flags: payload curve stable at every level 0–270 kg (the
  ladder's top; max stable 270). Paired 0-kg check PASS (largest margin used 0.26, line 1.0). Walker floors: survival
  1.0 everywhere, ratios 0.98–1.03; side22 FAST/FAST; watch rows field_hard 0.99 / 0.96 (es1 / es2), field_light,
  field_turn and ring_obst 1.00. Head model_28991 (sha256 108a36f4…). p3c took 4.41 h. **Stage 1 done: T* = p3c** by the
  coded rule (p3a 180 / 0.62, p3b 180 / 0.52, p3c 270 / 0.26 eligible; the highest max-stable wins), vs F19's T* = p3b
  at 135 kg. Above the D13 stop line (90 kg), so no question; by D13 RSD G1's top nominal cell is 270 kg (F19: 135).
  Force-free sim (D2): 270 kg is 1.7× this robot's mass, a sim capability only. Stage-1 wall-clock 24.9 h from H19's
  start, 0.8 h of it parked on the disk guard.
- 2026-11-27 19:16 Pre-dry fix (pinned-file follow-up of 11-26 12:19): `realized_plant.import_root` now reports the
  namespace portion a package's code came from (loaded submodules, else the first non-site-packages portion), so the
  `scripts` root names this worktree's parkour/scripts instead of Kit's extscache (commit 4820ff31; 54 hw1124 tests
  pass). The file is outside code_sha / eval_sha, so the chain's stage-1 pin holds; the Task 4 lock of the finished
  H19 run now reads it drifted, and nothing re-reads that lock. hw_dry_check A unchanged (it already requires every
  root under this worktree). Short post-T* dry (D16) started: `hw_queue.py config --run H19 --dry-mode short` (chain
  H19_sd; T* p3c model_28991, top_kg 270, levels L000–L270; 20-it stand-ins, distill 50; INJECT g1 TCTL_DUE + NOT_PASS,
  rt_confirm G_FAIL_ALSO, stand sn_read / sh_read HALT), runner detached via hw_queue_launch.sh.
- 2026-11-27 19:43 Short dry held at train_tdr (stop S1_train_tdr; rsd_train rc=6, PF12): the 20-iteration TDR
  stand-in's agent.yaml differed from T*'s only in `max_iterations` (20 vs 3000), a dry artefact; the official TDR
  runs 3000 = p3c's stage length, so the real run would pass. Fix 550303cf: under `--hwc-dry` PF12 also excepts
  `max_iterations`, only at exactly the dry's count; every other key is still compared (unit test). The aborted
  stand-in's run dir, log and record renamed `*.aborted_pf12` (not deleted) to free the name PF8 checks; `run --ack
  S1_train_tdr` at 19:46; PF1–PF13 PASS. Dry found it, as intended. Side note: the closed RSD campaign's test
  `test_fx_verdict_layer_on_recorded_sweep_stamps` fails on this branch (already on 11-26 12:17, before any delete:
  the sweep's own pin no longer matches this branch's code; its dr_stress raw is also gone now); the hw1124 chain
  never calls it.
- 2026-11-27 20:34 Short dry: train_tdr (61 s), g1_rows and the G1 branches ran: the one-row G1 read INCOMPLETE →
  injected PASS (recorded); forced TCTL_DUE ran the lazy TCTL arm; forced NOT_PASS → `feed_rt` (G1 FAIL-STRESS with N
  and R passing: TDR still feeds RT, disclosed). Then held at rt_prep (stop S2_rt_prep): `hw_rt rows-doc` crashed
  because the RT retention rows name the env files of the L000, top (L270) and x0.7 RSD cells, which RSD composes
  only for the cells it runs, and the short dry's one-row G1 ran the L090 cell alone (a full run's refarm prepares
  every REF cell). Fix 62ff123d: in a short dry only, rows-doc composes the missing cell envs with
  `rsd_lib.prepare_cell` (G1's own text); official configs compose nothing and still refuse a missing file (test;
  133 chain / RT tests pass). The rows doc confirms the record's 135-kg retention row follows T*'s ceiling:
  `R_field_light_L270` on H19's L270 level file (D13). `run --ack S2_rt_prep` 20:36; rt_baseline running.
- 2026-11-27 23:36 short dry: RT -> distill -> selection -> student all ran (rt_freeze gated slopes / ledge_up /
  ledge_down / pits / rubble, screening bands slopes b2 + ledge_down b2 (D10); pick c1 injected; rt_confirm ACCEPT
  injected + G_FAIL_ALSO injected -> the TDR fallback line queued too; student pick c29078; student N PASS injected),
  then HELD at S3_stand_preflight (23:13). Two real-run bugs, not dry artefacts: (1) the stand recipe is Task 4's
  pipeline.yaml (the chain's spec ends at T*), whose thresholds entry names thresholds_v1_2.json, which
  rsd_stand.thresholds() refuses (fix 9737c8ab: the spec's entry names the chain's thresholds_v1_2_hw1124.json, v1.2
  label kept). (2) p2_stand's pre-flight replays F19's and RSD's records (P1 / P2 / P1-on-P2 / P3 / P1r / P3r / K4 /
  P5) on v1.2, F19's T*, the legacy plant and the main checkout's rows; re-pointed to this chain they read under H19's
  T*, the hw1124 plant (D8's reader clause set) and the chain's roots (P2 88-307 clause diffs, P5 null; P1 SN HALT was
  the dry's sn_read inject leaking into the replay). Fix 2ccfcc6e + 472a54c2 (hw_p2_stand.hw_preflight): P4 here, by
  p2_stand's own terms (pinned by a test to its ok expression) with two read on this plant / branch -- T*'s driver env
  = F19's 27 keys + the four hw1124 plant keys (31) carrying this plant's values; stand scripts committed at HEAD (this
  branch's integration edits differ from main on purpose; the diff stays recorded) -- plus the thresholds file = v1.2
  but for the D9 amendment on no D1 / D2 line, and p2_stand's own pre-flight run in a clean legacy subprocess (P4
  stubbed, records in results/<run>/stand/<line>/preflight_legacy) judged by its own ok rule. Manual retry 23:29:
  every legacy replay equal (P1 sn / sh, P2 sn_calib / sh_read / sh_k5_calib / sh_lazy_rh_read / lazy K5, P1-on-P2,
  P3 re-anchored, P1r, P3r, K4, P5 estimator) -- the integration edits left the stand readers' legacy behaviour
  unchanged -- and thresholds ok; P4 then failed only those two terms. Short dry only: P4's walker-suite checks read
  the slots RT's one-row R_suite wrote (es1 required; es1 = T*'s driver env exactly, 0 kg). 86 hw1124 tests pass.
  `run --ack S3_stand_preflight` 23:36.
- 2026-11-28 00:46 (short dry H19_sd, stand): stand_preflight (hw_preflight, 368 s), refs, controls, rh_rows,
  rh_table and sn_train (20-it stand-in, SN_HW_d76f9f50_sn_s19 6655f1768be1) ran; HELD at S4_stand_sh_train: "the sn
  gate missing". A real-run bug: the queue ran sh_train before sn_rows / sn_read, but SH warm-starts from the SN head
  and rsd_stand.step_sh_train needs the SN gate. Behind it a second one: PLAN Rules make an SN HALT past the re-anchor
  rules accept-chance (the run continues with that head), but gate_ok refuses every HALT, so a real accepted SN HALT
  would have stopped at sh_train too. Fix 3115cbfb: STAND_STEPS = p2_stand's own order (sn_train, sn_rows, sn_read,
  sh_train, sh_table, sh_rows, sh_read; controls / R_h table still up front; STAGE_H follows); a stand read decision
  records its gate file + sha256, and hw_p2_stand's gate_ok passes a HALT only on the chain's latest
  stand_<sid>_read decision being accept_chance on those gate bytes. The dry's sn_train ran on the earlier
  hw_p2_stand.py bytes (the change touches only gate_ok, which sn_train does not call), so the recorded pre-flight is
  no longer fresh for this file; only sn_train checks that, and it is done. 193 hw1124 + RT tests pass.
  `run --ack S4_stand_sh_train` 00:51 (resumed at stand_sn_rows).
- 2026-11-28 01:42 (short dry H19_sd, stand): sn_rows, sn_read (SN gate HALT on the 20-it stand-in, not re-anchored
  -> accept_chance, injected record), sh_train (passed by 3115cbfb's accepted-HALT check), sh_table and sh_rows ran;
  HELD at S5_stand_sh_read on a bare "rc=4". The SH gate HALT itself is the expected dry read (20-it heads; one row
  per family leaves every es2 cell pending, so sh_read rc 3, K5 sn_calib rc 2 and K4's es2 counts unreadable are
  dry artefacts). A real-run bug: p2_stand's SH END note lists the HALT lines (4473 chars) and the queue searched a
  3000-char tail, so it lost the note and stopped instead of accept-chance (PLAN Rules). Fix 70db0e1a: the END note
  is the last matching line of the stage log's latest invocation, read whole. 194 hw1124 + RT tests pass.
  `run --ack S5_stand_sh_read` 01:46 (sh_read re-runs, then the TDR fallback line).
- 2026-11-28 02:20 (short dry H19_sd, TDR fallback line): sh_read re-ran (SH gate HALT, the note now read whole ->
  accept_chance, injected record); fallback_distill and fallback_selection ran (student pick c29059); HELD at
  S6_fallback_stand_preflight: P4's walker 0-kg suite checks read no stamps (legacy replays and the thresholds check
  passed). A dry-line bug: the fallback line walks heads.tdr, whose record has no suite slots (the real fallback sets
  heads.teacher = TDR with them, on main). Fix 62bee4c8: hw_chain.suite_slots / SUITE_PREFIX shared by
  hw_queue._teacher and hw_p2_stand's tdr line (TDR's own RT6 R_suite rows). Probe: es1 = TDR's complete stamp, T*'s
  driver env exactly, 0 kg -> both checks true; es2 absent (short dry). 195 hw1124 + RT tests pass.
  `run --ack S6_fallback_stand_preflight` 02:23.
- 2026-11-28 03:01 SHORT POST-T* DRY ENDED (H19_sd): the TDR fallback line's stand preflight (370 s), refs, sn_train,
  sn_rows and sn_read (SN gate HALT on the stand-in -> accept_chance, injected record) ran to `done`. hw_dry_check:
  20/21 first; D.no_stop counted the six fixed-and-acknowledged stops as held. Fix f4798f1c: a stop is resolved when a
  later parent ack names its stage and the stage is done (the PLAN's fix-and-retry path); the queue holds none. Re-run
  **21/21 PASS** (results/H19_sd/dry_check.json): A every eval stamp (85) and training / DAgger run (8) names
  A15+B_hw1124 + hw_2026_11_24 + this worktree's roots; B realized knobs = the generated envs for TDR, TCTL, RT and both
  students; C the 0.733 h_meas line in the file, rsd_lib / stress_read, a G1 cell re-read and a prescreen level read;
  D every reader verdict real or recorded-injected, no held stop; E TCTL, G1 not-PASS, RT pick + confirm rows, the TDR
  fallback line through SN, the re-anchor and lazy R_h reads, the env files. PLAN step 5's other reads, by hand:
  sh_read emits h_settled 0.9134 / h_min 0.602 / h_max 1.289; the K5 rows run the zero command at h_settled 0.9134
  with the chain's SH head executing (stand_ckpt = SH_HW_d76f9f50_sh_s19 model_20, specialist sha 71c24ec1; the
  core's `stand_net_ckpt` field is sh_core's recorded constant, not the executor); payload_read on hw1124 = 159.3 kg,
  hip 500 N / 26.6 mm/s (YH8), knee 500 N / 33.5 mm/s, legacy unchanged; SH trainer per-reset starts walk 0.516 /
  table 0.379 / random 0.105 / ground 0 (recipe 0.5 / 0.4 / 0.1 / 0), table poses knee-folded 0.73 / random-fold 0.27
  (recipe 0.75 / 0.25), tops 0.635-0.655, commands 0.602-1.288, 0 violations; R_h alone on the gated 0.635 cells
  STOOD 100/100 knee-folded and random in es1 and es2, 0 falls -- at or above any legacy value - 5 pp, so the
  stop-and-ask bar is met (no legacy R_h-alone table record is among the chain's inputs; the record's SH head at 0.635
  read 98 / 96 es1, 95 / 98 es2 for context). The apex / s1 income reads were stage 1's (11-26). Stage-1 dry +
  post-T* dry together cover PLAN step 5. Real-run bugs the dry found and fixed: PF12 iteration key (550303cf), the
  rows-doc cell envs (62ff123d), the stand thresholds file (9737c8ab), the hw stand pre-flight (2ccfcc6e, 472a54c2),
  the stand order + accepted SN HALT (3115cbfb), the long END note (70db0e1a), the fallback walker's slots (62bee4c8).
- 2026-11-28 03:10 STAGES 2-5 (PLAN step 7): `hw_queue.py config --spec pipeline.yaml --run H19` (chain H19: not dry,
  TDR 3000 / TCTL 3000 / RT 1010 / distill 5000 / SN 4000 / SH 5000 its, no INJECT, heads empty; T* p3c model_28991,
  top_kg 270). Budget: 32.8 h elapsed since H19's start (11-26 18:20) + 46.0 h of stages (+3.5 h if TCTL is due) =
  79-82 h projected, under the 90 h stop. Runner detached via hw_queue_launch.sh.
- 2026-11-28 10:02 HELD S1_g1 -- G1 FAIL-REGRESSION (PLAN Rules: a G1 N or R failure, stop and ask). refarm (2.2 h),
  TDR = T* + 3000 its under DR 0.6:1.35:12000 (model_31990, a3b201c1, 1.25 h) and the G1 + closing rows (3.5 h) ran
  clean. S PASS (all 5 rod-speed cells, both env seeds); N PASS (field_light L000 0.995 vs T* 0.995, L090 1.000 vs
  0.995, L270 0.85 vs 0.82, all non-inferior); closing match. R FAIL on 6 lines, the same 3 on both env seeds, each
  7-14 SE: track_err side +0.025 / +0.030 (margin 0.021), diag +0.052 / +0.049 (0.029), yaw_progress turn +0.012 /
  +0.012 (0.0066). At nominal L000, T* -> TDR: side ratio 0.991 -> 0.966, diag 0.982 -> 0.930, turn yaw progress
  0.178 -> 0.166 (es1; es2 alike); fwd 1.024 -> 1.000 and move_turn 0.78 -> 0.82 improve; survival 1.0 throughout,
  field_hard 0.955 vs 0.98 inside its margin. DR NULL at the dose line: x0.7 L090 field_light T* 0.99 = TDR 0.99
  (legacy: T* 0.60, TDR 0.93), so the lazy-control trigger is false, TCTL never comes due and G1 has no attribution.
  By hand at x0.7 L090 (es1 / es2): side T* 0.844 / 0.848, TDR 0.841 / 0.839; diag T* 0.894 / 0.897, TDR 0.809 /
  0.809; turn yaw progress T* 0.153 / 0.154, TDR 0.166 / 0.166; move_turn T* 0.66, TDR 0.72 -- under stress TDR turns
  better, diag is slower at every speed. For context, the legacy TDR's R had side and diag BETTER than its T*. Cause
  undetermined (one seed): rod-speed DR on this plant's slower YH8 hip, or 3000 more its. RT_train / both distills keep
  DR 0.6:1.35 (no ramp) whatever G1 says. GPU kept busy (D4): ba9d5d06 adds `hw_queue.py control tctl` (the TCTL arm,
  exactly st_tctl, only while held at g1, NO decision recorded, the stop untouched; a parent feed_rt over the stop
  stays disclosed); launched 10:10 (`hw_queue_launch.sh CONFIG control tctl`), its TCTL_CELLS rows (nominal L090,
  x0.7, x0.8) give the attribution. Budget: 39.8 h elapsed; 78.8 h projected, 82.3 h with TCTL. Asked Nick; RT waits
  on his answer (`run --ack S1_g1 --resolve g1=feed_rt` = TDR feeds RT, disclosed).
- 2026-11-28 11:58 NICK ANSWERED S1_g1: "Accept" (to: accept TDR with the G1 failure disclosed and start RT once
  TCTL's rows land). TDR (model_31990, a3b201c1) feeds RT; the G1 verdict stays FAIL-REGRESSION, disclosed in every
  downstream read and the REPORT. The TCTL control's training ended 11:24 (1.2 h, faster than the 3.5 h budget); its
  rows are running. RT starts with `hw_queue_launch.sh CONFIG --ack S1_g1 --resolve g1=feed_rt` as soon as the control
  releases the queue lock (CONTROL_END).
- 2026-11-28 12:30 RESUMED: `hw_queue_launch.sh CONFIG --ack S1_g1 --resolve g1=feed_rt` (Nick's "Accept"). g1 re-read
  (28 s) -> DECIDE feed_rt, RESOLVED BY THE PARENT; queue_state g1 = {verdict FAIL-REGRESSION, disclose True}; rt_prep
  done, rt_baseline started 12:29:55.
- 2026-11-28 12:29 TCTL CONTROL DONE (head 62b88316 = T* + 3000 its, no DR; training 1.2 h, TCTL_CELLS rows 1.1 h).
  Attribution of TDR's R failure, L090 suite medians es1 / es2 (T* | TCTL | TDR):
    nominal  side 0.977/0.976 | 0.980/0.981 | 0.935/0.934   diag 0.998/0.990 | 0.952/0.955 | 0.915/0.915
             turn yaw 0.169/0.170 | 0.160/0.161 | 0.167/0.167   fwd 0.995/1.000 | 0.968/0.968 | 0.982/0.984
             move_turn 0.774/0.766 | 0.787/0.789 | 0.795/0.800
    x0.8     side 0.891/0.891 | 0.902/0.904 | 0.877/0.879   diag 0.923/0.927 | 0.920/0.921 | 0.845/0.846
             turn yaw 0.163/0.163 | 0.151/0.150 | 0.169/0.170   move_turn 0.702/0.699 | 0.710/0.716 | 0.748/0.754
    x0.7     side 0.844/0.848 | 0.863/0.864 | 0.841/0.839   diag 0.894/0.897 | 0.887/0.885 | 0.809/0.809
             turn yaw 0.153/0.154 | 0.147/0.146 | 0.166/0.166   move_turn 0.659/0.661 | 0.673/0.675 | 0.715/0.722
    field_light completion 0.98-1.00 for all three arms in all three cells (saturated; no arm separates).
  Reading: the side loss is all DR (TCTL matches T*); the diag loss is about half the extra its (TCTL -0.04) and half
  DR (a further -0.04 nominal, -0.08 at x0.7/x0.8); the turn loss is the extra its (TCTL -0.009), and DR wins most of
  it back nominally and beats both arms under slow rods (+0.013 to +0.020 yaw progress, +0.05 move_turn). fwd drops
  with the extra its, DR halves that. So rod-speed DR on this plant trades translation speed (side, diag) for turning;
  it buys no completion, because the 0.7x rod cells no longer stress field_light completion on the 500 N hip plant
  (T* already 0.98-1.00), which is why the lazy-control trigger read false. One training seed per arm (same-seed
  training is a replay, so this is one contrast, not a sample). Consequence: RT and both distills train under the same
  DR, so expect the side / diag track_err lines to stay behind T* at the RT gate; the decision (Nick's Accept) stands.
- 2026-11-29 15:05 CHAIN END (queue `HWQ END run H19`). Stages after the S1_g1 resume, as the queue decided them:
  rt_baseline 2.6 h, rt_freeze (gated slopes / ledge_up / ledge_down / pits / rubble; screening bands slopes b3,
  ledge_down b2), RT_train 1010 its from TDR (0.6 h), rt_screen 1.4 h. EMPTY PICK POOL (D14): both candidates regress
  on both gated kinds vs TDR -- c1 (32500) slopes b3 0.28 vs 0.525, ledge_down b2 0.625 vs 0.76; c2 (32999) slopes
  0.445 vs 0.525, ledge_down 0.475 vs 0.76 -- so TDR is the teacher for the student and the stands (PLAN Rules,
  disclosed; rt_confirm skipped, terrain WATCH dropped). Cause undetermined (one seed). Distill 9.6 h -> selection
  pick c35000 (8327babd); student N PASS (field_hard 0.9625 vs TDR 0.945; field_light L000 1.000 vs 1.000; x0.7 L090
  0.995 vs 1.000, double launch). Stands beside TDR: SN 4000 its (e27177dd), SH 5000 its (3cdde4bf).
- 2026-11-29 15:16 STAND HALTS WERE A READER-KEY BUG (PLAN Rules: INVALID -> fix the cause, re-read). The queue read
  both SN (11:31) and SH (15:05) as HALT on "walkstop stand falls (count) es1/es2 <= max(1, Z1's count)" and recorded
  accept_chance (decisions 8, 9). The lines were `missing: clause not in the reader's output`: on hw1124 sn_calib
  writes that clause under its D8 floor-term key ("... <= 1 (Z1 floor term, hw1124 D8)") while the thresholds lines
  keep v1.2's text. Both heads read 0 walkstop stand falls on both env seeds (line 1), as did REFS / HOLD / R.
  de0f0ab3 resolves that one line shape to the floor-term clause (only where the calib doc discloses D8's floor term;
  unit test added, 199 pass). Re-read with the queue's own commands (`hw_p2.py stand sn_read|sh_read --line main`,
  CPU only): SN HALT -> PASS (35 decisive, 0 halt), SH HALT -> PASS (101 decisive, 0 halt); only those 4 lines
  changed. The pre-fix gate files are kept as gates/*.keymismatch_20261129.json; decisions.json still carries the
  queue's accept_chance entries, superseded by this entry. Body height: the controls sit KNIFE-EDGE (within 0.005 m
  of the 0.03 line against REFS) on all four suite / walkstop cells; the heads pass them.
- 2026-11-29 15:23 STEP 8 ZERO-SHOT CONTROL LAUNCHED (report-only; eb62c5b1, reads 2nd commit). The record's nets
  (policy/manifest.yaml, shas checked): c1 6d1f29be, C1S 6b48ef33, SH_RT 6f8b558e, on A15+B_hw1124. One detached
  serial runner under the queue lock (`scripts/hw_zs_launch.sh`, sentinels queue/zs.log): (1) the N rows in their own
  rsd_gate registry results/H19/p2/zs -- C1S both launches of every N row (AUDIT step 8: depth-student rows
  double-launched and pooled), PICK's second field_hard / L000 launch (so both students pool two launches), c1 once
  as TDR's teacher-side comparator: 30 rows; (2) SH_RT on the SH head's 4 height + 9 K5 rows and its table test,
  BESIDE TDR on H19's walker spec (only the stand net differs; the record paired SH_RT with c1 -- a design choice,
  disclosed); (3) c1 on the RT screen rows (slopes b3, ledge_down b2, R_suite; es1-2), 6 rows. Reads: `hw_p2.py
  zs-read` (new >= zero-shot - max(0.05, 2 SE) per N row), `hw_p2.py stand zs_read` (the SH gate on SH_RT ->
  gates/sh_zs.json), `hw_rt.py zs-read` (the RT pick's reader on c1 vs TDR). Same day as H19's student rows (05:37-
  06:53) and double-launched. ~3.4 GPU-h.
- 2026-11-29 18:24 STEP 8: SH_RT RUNS BESIDE c1, NOT TDR (decide-record-notify; ba799c9b). The N rows finished
  (30/30, 17:17). The first SH_RT row beside TDR was refused before its first step: sn_stand_net_eval's bind_s1
  found "the stand checkpoint's estimator differs from S1's" (PLAN D1 / map risk L5: a stand net carries its walker's
  frozen estimator). The Kit process then hung to run_arm's 1 h timeout (rc=5 at 18:17, no stamp; the row dir
  SHZS_RT_a3b201c1 holds only that log, kept). CPU check: SH_RT's estimator == c1's, != TDR's. So the 15:23 design
  (SH_RT beside TDR, "only the stand net differs") cannot run; the zero-shot stand rows now run the record's pair
  c1 + SH_RT (row names SHZS_RT_6d1f29be(z)) with the same overlay, rows, deadband and mask as the H19 SH head's, and
  SN_WALKER_ST = this run's REFS suite@1 stamp (the row eval reads only its env_vars, which differ from the record's
  own c1 REFS stamp in the 5 plant variables alone). The stand comparison is therefore stack vs stack -- TDR + SH vs
  c1 + SH_RT -- which is the PLAN's wording ("keep the old nets on the new leg"); the SH gate read on SH_RT
  (gates/sh_zs.json) uses TDR's REFS and controls and is descriptive only. A CPU estimator check now refuses a
  mismatched pair before any launch. Relaunched 18:23 (N rows skip as complete). Lost: 1 GPU-h.
  N READ (CPU, 18:27; results/H19/p2/zs/zs_n.json): NON-INFERIOR on every row. Student PICK vs C1S (two launches
  pooled, n 400 / 200): field_hard 0.961 vs 0.884, L000 1.000 vs 0.965, x0.7 L090 0.995 vs 0.715; walker TDR vs c1
  (one launch, both 11-29): field_hard 0.945 vs 0.8975, L000 1.000 vs 0.960, x0.7 L090 1.000 vs 0.640. Each pair's
  two launches agree within 0.0075 (no class flip).
- 2026-11-29 20:04 STEP 8 DONE (`HWZ END` 20:03; GPU idle since). Second stop 19:24: the zero-shot table test refused
  before Kit ("eval stamp is not an S1 s18 stamp": sh_table_test wants the eval stamp's checkpoint = the walker
  spec's); 60cf4a40 points the table env at c1's own K5 suite@1 row (env_vars, plant and task checked equal to this
  run's REFS suite@1 stamp) and drops the default R_h videos (report-only). Reads (CPU):
  STAND (`hw_p2.py stand zs_read`, gates/sh_zs.json): c1 + SH_RT HALT 99/101 vs TDR + SH PASS 101/101. Misses: K6
  homed share bin0 es2 0.855 vs line 0.857 (SH 0.885); K5 G5 walkstop es1 |body height - REFS| 0.03018 vs 0.03
  (SH 0.02895). Stand-only lines (K1-K4, K6, K5 G1-G3) 87/88 vs 88/88; REFS / HOLD-relative lines (K5 G4-G5) 12/13
  vs 13/13 (walker-confounded: sh_read marks the K5 cell INVALID, s1 checkpoint != REFS's). K5 G4 field_hard
  completion 0.8775 vs 0.95. Tables STOOD 1.00, 0 falls, both stacks.
  TERRAIN (`hw_rt.py zs-read`, rt/zs_read.json): record c1 vs TDR, slopes b3 success 0.455 vs 0.525 (no regress at
  margin 0.073), ledge_down b2 0.66 vs 0.76 (regress, margin 0.084); 0-kg suite z = -6.79 (fwd / side track error,
  move_turn ratio, yaw progress worse; survival 1.00). PLAN step 9 verdict: every new net non-inferior to the record
  net in its place on every compared row.
  CORRECTION to the 15:16 entry: the body-height controls are KNIFE-EDGE on three of the four cells, not all four
  (suite es1 spare -0.00528 m, body_height_measured.json). The 15:23 entry's "SH_RT beside TDR" is superseded by
  18:24. REPORT §3 / §7 filled; fable·high number check (claude-fable-5-2) found 5 wrong items (c1 = TDR + 509, not
  T* + 509; K5 rows at 0.913 m on this plant, not 1.064; the record's G read is es5-6; the knife-edge count; the header's
  CHARTER claim) plus wording and rounding, all applied.
- 2026-11-29 20:58 BAKE STEP 10: Nick answered "1" (= REPORT §7 option 2, "Measure, then bake"). Before any bake:
  PICK vs the record's C1S on RT's screen rows (slopes b3, ledge_down b2, role student, es1-2, each row launched twice:
  16 rows, `hw_rt.py run --block szs`, names RTS_<sha8>_<row>[_RL], student row timeout 5400 s), then `hw_rt.py
  szs-read` (both launches pooled per (es, env_index); PICK >= C1S - max(0.05, 2 SE) on success and completion,
  report-only) -> results/H19/rt/szs_read.json. Dry pass 16 rows, --policy-role student, the student task; the kind
  env carries none of omni_student_spec's 22 refused runner keys. The bake itself (policy/ write) still waits for
  Nick's yes on that result.
- 2026-11-29 21:35 STUDENT TERRAIN READ DONE (`HWS END`; 16 rows 20:22-21:35, fail 0; `hw_rt.py szs-read` ->
  results/H19/rt/szs_read.json): NON-INFERIOR, PICK over C1S on both kinds, both statistics (pooled two launches,
  n 200): slopes b3 success 0.475 vs 0.195 (line 0.131), completion 0.845 vs 0.595; ledge_down b2 success 0.85 vs
  0.595 (line 0.531), completion 0.88 vs 0.605. Launches agree within 0.01. Descriptive: PICK's ledge_down b2 success
  0.85 is above TDR's 0.76 on the same env seeds. REPORT §3 / §6 / §7 updated; BAKE_PLAN.md written (TDR as the walker
  of record, the stand nets carry its estimator; every H19 stage bundled, F19 precedent; the record's lineage to
  `superseded` with files kept; plant -> A15+B_hw1124; merge separate). Waits for Nick's bake yes.
- 2026-11-30 BAKE APPROVED: Nick "Yes, bake" (answering "Bake H19 as the omni policy of record per BAKE_PLAN.md?",
  options: yes as planned with every H19 stage bundled / heads only / no bake). Executing BAKE_PLAN.md §4 with its §3
  defaults; nothing pushed, no merge.
- 2026-11-30 BAKE DONE (local commit B; nothing pushed, no merge). Nick: "Yes, bake" (BAKE_PLAN.md §2-§4 binding,
  §3 defaults: every H19 stage bundled). H19 is the omni policy of record in crab_hex_omni_task/policy/:
  current h19_10_p3c_rodspeed_dr (TDR a3b201c1), stages h19_1_s1 .. h19_9_p3c_payload270 (T* 108a36f4), depth student
  h19_11_student (PICK 8327babd: ONNX pair + io json bundled, .pt cited), stand network h19_stand_net (SH 3cdde4bf,
  warm-start ancestor SN e27177dd); plant A15+B_hw1124 (per-command KRABBY_PLANT, never exported). The record's
  lineage moved to `superseded` with every file kept (F19_RT kind lineage: f19_1 .. f19_8 + rsd_9 + rt_11;
  RT_student; SH_RT; SN_RT). `bundle_policy.py --check`: 11 stages (1 cited, not bundled: h19_11_student) + stand
  network h19_stand_net (+ warm-start ancestor model_4000.pt) + 33 kept superseded files, current
  h19_10_p3c_rodspeed_dr: OK. Steps: hardlinks of the 11 worktree-only run dirs into the main checkout (link count 2,
  shas re-checked); ONNX export (scripts/hw_onnx.py, parity 1.07e-6 / 1.19e-7, io json == rt_12_student's); CPU
  pairing (results/H19/bake/pairing.json: SN / SH / PICK carry TDR's estimator, PICK's teacher is TDR, SH warm start
  = SN); commit A 701f2f70 (the records); build by an opus·high agent (manifest +1939 lines, policy README regenerated,
  tests/unit/test_policy_of_record_omni.py rewritten: every old check kept as test_record_* on the record view, 14 new
  source-based live checks; docs); bundle_policy.py gains a plant sentence for a non-main plant (a main-plant
  manifest renders its README byte-identical, test + direct check). Two independent sonnet·high verifiers: PASS (every
  file and kept file re-hashed; moved blocks parsed-equal to HEAD; 45 numbers re-derived, 0 mismatches; pins and
  code / eval pathspecs untouched); their stale-doc findings fixed (docs/crab-hexapod-plant.md hw1124 row + heads
  table, the omni README's "beside c1"). Tests: policy + layout 159 pass; whole unit suite failure set identical to
  the pre-bake baseline (26 failed + 58 collection errors, all firmware / zmq, none new). Bake videos (on the same
  file bytes, scripts/hw_bake_videos.sh, the record's p2_bake_videos.sh re-pointed; the recorder needed
  KRABBY_PLANT / SN_PLANT for facts_hw1124.json): two TDR + SH mixes (field_medium / field_max) and a 60-s student
  clip, phone copies sent. Left as disclosed: 24 legacy followups still read "at c1" (untouched by design); the PICK
  pairing test reads pairing.json rather than the .pt; the plant exists only on this branch (merge = Nick's call on
  the default-plant mass + a Task 4 relock).
