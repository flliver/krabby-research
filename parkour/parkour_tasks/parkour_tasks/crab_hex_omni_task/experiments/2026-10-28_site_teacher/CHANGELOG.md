# CHANGELOG — 2026-10-28_site_teacher

- 2026-10-28 `5d5dcde2`: PLAN approved (audited, 3 passes), DESIGN rev 1, construction-terrain lit review filed;
  phase-1 code, default off (site terrain + blockers, kind raster, FK caps, per-kind curriculum, void / edge / blocker
  / slack terms, obs layout v2 fixing bugs a and b, scan ablation, site physics DR, readout / recorder / probes tooling).
- 2026-10-28 `4e8a4d7d`: step-6 GPU queue, manifest and env files (dry-run validated); `ed41d30f`, `cdde9ecb`,
  `d2e809a1`: obs_dump check fixes (bug b confirmed live).
- 2026-10-29 `f79d978e`: step-6 smokes and neutrality PASS; site_rec pair two-tier rule (rollout bitwise, force ≤ 4 ULP).
- 2026-10-29 `c31b0f50`: STOP 0 frozen, `thresholds_site_v1.json` 98f2ea0a (primaries trench + ledge_down); read-out
  fixes from two independent reviews.
- 2026-10-29 `55f49493`: step-7 pilot queue and env (STOP-0 doses), STOP-1 defaults.
- 2026-10-29 `ead46daf`: step-8 chain spec, preflight spec, pre-pin decisions.
- 2026-10-29 `792c45fa`: STOP 1 read (blocker stop-and-ask) and diagnosis; `launch_candidates.sh` PYTHONPATH fix.
- 2026-10-29 `93bc17a3`: user decision at STOP 1 (full re-plan first); preflight try 2 PASS.
- 2026-10-29 `4ab498bc`: obstacle-avoidance lit review, CPU probes G / K / F, PLAN_rev1 audited (3 passes).
- 2026-10-29 `014b3a6b`: PLAN_rev1 approved (Q1 a, Q2 no window, Q4 a, Q5 a).
- 2026-10-29 `23e8d9e9`: R2 code move (corridor slack, critic group, loc promotion, B4, M1, telemetry) + R3 CPU
  acceptance PASS; code_sha 794c4816.
- 2026-10-29 `1bdd3c6e`: R3b chain-spec edit and re-lock; PF2 generated.
- 2026-10-29 `f38af425`, `fceda5df`: distillation runner critic fix; code_sha 525161a7; both specs re-locked.
- 2026-10-29 `bc38f6b8`: PF2 PASS, Student-Play load fix verified, R4 neutrality (class rule PASS), T\* STOP-1b rows.
- 2026-10-29 `90ee4ada`: STOP 1b read — stop and ask (stopping not learned, V 1.00; T1 fails on both primaries).
- 2026-10-30 `44f5b22d`: STOP 1b CPU diagnosis, memo and independent critique.
- 2026-10-30 `557efc92`: STOP 1b answers — pre-check rows, gate e v1.1 `dcb068d5` (relative lines only), frozen
  site-it-3000 early line `3eef9e30`, R7 M1 estimate; user trench-rung decision (keep B4 + loc; gate the shallow rows
  at step 9).
- 2026-10-30 `3d8441cc`: M1 cap 3 and chain re-lock; step-9 shallow gate (v1.2 `5ff06a2a`, `readout_v1_2.py`);
  early-read watcher.
- 2026-10-30 `51dd9420`: step 8 seed A launched.
- 2026-10-30 `5ffd4cb8`: seed A s1–c6x PASS; site it-3000 early read RECORD_NOTIFY (stall monitor fired).
- 2026-10-31 `0e84ee3c`: site it-6000 early read RECORD_NOTIFY (stall persists).
- 2026-10-31 `3b906a94`: site-stage gate PASS (field_hard 0.725); p3a launched.
- 2026-10-31 `50a139ba`: p3a HALT (stable_at_90 45; zero_kg use 1.80) and diagnosis.
- 2026-10-31 `303f64de`: user decision 1 (accept p3a and disclose, not chance; run p3b) and decision 2.
- 2026-10-31 `e7f3ac33`: p3b CEILING (max_stable 135), paired 0-kg FAIL (back overshoot 1.13 ×) and diagnosis.
- 2026-10-31 `0bd59d49`: user decision 3 (override the step-9 precondition; es3–4 only if b and c pass).
- 2026-10-31 `6452916e`: step-9 launch (fill copy `0c983169`, SITE9_new env, site-DR manifest, queue, relaunch rule).
- 2026-10-31 `c92d9744`: step-9 es1–2 read — a / b / c / d FAIL, e PASS, not accepted, HALT; b-fail diagnosis.
- 2026-10-31 close commit (this one): user decision 4 (close now); REPORT.md, CHANGELOG.md, LOG, memory. Not
  accepted; nothing baked, bundled or pushed; T\* and F19 stay of record.
