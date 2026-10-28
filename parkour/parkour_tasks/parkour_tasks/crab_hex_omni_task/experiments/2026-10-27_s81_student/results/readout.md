### PLAN step 6 read-out

T* pairing: new-env T* rows (the step-3b anchor was NOT bitwise equal to the saved F19 row: LOG 2026-10-27 step 3); es1 = the step-3b anchor, es2 = the queue's --tstar-es2 row.

#### New rig (M_ZED_S2_E1) — THE RESULT — no regression: **PASS** = field_hard rule **PASS** (window clears; 3 / 3 checkpoints clear (c26800 clear, c26900 clear, c27000 clear)) AND suite floors **PASS**

Verdict = the field_hard rule (window clears AND ≥ 2 of 3 checkpoints clear) AND the +1008 suite floors when read; FAIL in either part is FAIL, INVALID / INCOMPLETE in either part carries through.

T* es1 = 0.880; line = T* − max(0.05, 2·SE_diff) (F19 sel `completion_pairs`).

| read | es1 completion | T* | SE_diff | margin | line | status |
|---|---|---|---|---|---|---|
| c26800 first launch | 0.900 | 0.880 | 0.0441 | 0.0882 | 0.7918 | clear |
| c26900 first launch | 0.930 | 0.880 | 0.0406 | 0.0812 | 0.7988 | clear |
| c27000 first launch | 0.860 | 0.880 | 0.0447 | 0.0893 | 0.7907 | clear (first clears; repeat 0.860 clears) |
| window (c26800/c26900/c27000, per-env_index mean) | 0.8967 | 0.880 | 0.0362 | 0.0724 | 0.8076 | clear |
| report-only: c27000 pooled es1+es2 | 0.850 | 0.870 | 0.0329 | 0.0658 | 0.8042 | clear |

Suite floors at +1008 (es1, F19 sel `floor_reads`; part of the no-regression verdict): **PASS**

| line | value | floor | pass |
|---|---|---|---|
| translate survival, fwd | 1.0000 | 0.90 | yes |
| translate ratio, fwd | 0.9900 | 0.70 | yes |
| translate survival, side | 1.0000 | 0.90 | yes |
| translate ratio, side | 1.0508 | 0.70 | yes |
| translate survival, back | 1.0000 | 0.90 | yes |
| translate ratio, back | 0.9836 | 0.70 | yes |
| translate survival, diag | 1.0000 | 0.90 | yes |
| translate ratio, diag | 1.0156 | 0.70 | yes |

#### Zero-depth control (same field_hard rule, for reference; no suite row for this arm) — no regression: **PASS** = field_hard rule alone (window clears; 3 / 3 checkpoints clear (c26800 clear, c26900 clear, c27000 clear)); suite floors not part of this verdict

Verdict = the field_hard rule (window clears AND ≥ 2 of 3 checkpoints clear) AND the +1008 suite floors when read; FAIL in either part is FAIL, INVALID / INCOMPLETE in either part carries through.

T* es1 = 0.880; line = T* − max(0.05, 2·SE_diff) (F19 sel `completion_pairs`).

| read | es1 completion | T* | SE_diff | margin | line | status |
|---|---|---|---|---|---|---|
| c26800 first launch | 0.920 | 0.880 | 0.0444 | 0.0889 | 0.7911 | clear |
| c26900 first launch | 0.900 | 0.880 | 0.0395 | 0.0789 | 0.8011 | clear |
| c27000 first launch | 0.890 | 0.880 | 0.0452 | 0.0904 | 0.7896 | clear (first clears; repeat 0.880 clears) |
| window (c26800/c26900/c27000, per-env_index mean) | 0.9033 | 0.880 | 0.0354 | 0.0708 | 0.8092 | clear |
| report-only: c27000 pooled es1+es2 | 0.890 | 0.870 | 0.0328 | 0.0656 | 0.8044 | clear |

#### Noise: +1008 first vs repeat launch

| student | bitwise equal | first | repeat | delta | episodes flipping | flag |
|---|---|---|---|---|---|---|
| rig | no | 0.860 | 0.860 | +0.000 | 26 | BETWEEN-LAUNCH DIFFERENCE: two process-state classes at +1008 (rig); completion 0.860 vs 0.860 (delta +0.000, 26 episodes flip); both classes reported, no difference <= 0.04 is read as an effect |
| zero | no | 0.890 | 0.880 | -0.010 | 21 | BETWEEN-LAUNCH DIFFERENCE: two process-state classes at +1008 (zero); completion 0.890 vs 0.880 (delta -0.010, 21 episodes flip); both classes reported, no difference <= 0.04 is read as an effect |


#### Uses the cameras (report-only): OK

| read | rig | zero | rig − zero | SE | ≤ 0.04 |
|---|---|---|---|---|---|
| c26800 es1 | 0.900 | 0.920 | -0.020 | 0.0418 | yes |
| c26900 es1 | 0.930 | 0.900 | +0.030 | 0.0384 | yes |
| c27000 es1 | 0.860 | 0.890 | -0.030 | 0.0454 | yes |
| window (per-env_index mean) | 0.8967 | 0.9033 | -0.0067 | 0.0245 | yes |
| c27000 first / repeat launch pairs | | | -0.030 / -0.020 | | two classes seen: yes |
| depth_actor_loss, mean of last 100 its | 0.6335 | 0.6367 | -0.0032 | | rig OK, zero OK |

**readable_as_use: NO** — failed conditions: window rig - zero difference > 0.04; window difference beyond 2 SE; effect (> 0.04, same sign) in both +1008 launch pairs
Flags: window rig - zero = -0.007 (<= 0.04): NOT read as an effect; a null does NOT show the cameras are unused
Rules: a difference <= 0.04 is not read as an effect / a difference seen in only one process-state class is not read as camera use / a null does NOT show the cameras are unused (T* is barely scan-responsive; no omni row was perception-limited in the Task-4 diagnostic) / detectable difference ~0.07 (2 SE), ~0.10 at 80 % power; distillation run-to-run variance is unmeasured, so every between-run contrast understates its uncertainty

#### holes@1 (report-only, Student-Play, rig c27000 vs T*): OK

| statistic (paired, n = 100) | rig | T* | rig − T* | SE |
|---|---|---|---|---|
| schedule fraction survived (n_steps / 3675) | 0.423 | 0.421 | +0.001 | 0.0124 |
| distance before fall, xy path (m) | 4.86 | 4.86 | -0.00 | 0.12 |
| net xy displacement (m) | 3.01 | 3.00 | +0.00 | 0.05 |
| completion (shown, no line) | 0.120 | 0.110 | | |
| falls | 88 | 89 | | |

#### Rows

| row | status | stamp | code_sha / eval_sha | problems; notes |
|---|---|---|---|---|
| S81ST_rig_c26800 field_hard__omni es1 | OK | 2026-10-28_02-59-09 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c26900 field_hard__omni es1 | OK | 2026-10-28_03-12-31 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c27000 field_hard__omni es1 | OK | 2026-10-28_03-25-55 | f1a7c68b / 9fe964d7 | — |
| S81ST_zero_c26800 field_hard__omni es1 | OK | 2026-10-28_03-05-51 | f1a7c68b / 9fe964d7 | — |
| S81ST_zero_c26900 field_hard__omni es1 | OK | 2026-10-28_03-19-14 | f1a7c68b / 9fe964d7 | — |
| S81ST_zero_c27000 field_hard__omni es1 | OK | 2026-10-28_03-32-37 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c27000 field_hard__omni es2 | OK | 2026-10-28_03-39-18 | f1a7c68b / 9fe964d7 | — |
| S81ST_zero_c27000 field_hard__omni es2 | OK | 2026-10-28_03-46-01 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c27000_rep field_hard__omni es1 | OK | 2026-10-28_03-52-47 | f1a7c68b / 9fe964d7 | — |
| S81ST_zero_c27000_rep field_hard__omni es1 | OK | 2026-10-28_03-59-27 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c27000 suite__omni es1 | OK | 2026-10-28_04-06-09 | f1a7c68b / 9fe964d7 | — |
| S81ST_rig_c27000 holes__omni es1 | OK | 2026-10-28_04-19-14 | f1a7c68b / 9fe964d7 | — |
| S81ST_tstar holes__omni es1 | OK | 2026-10-28_04-25-50 | f1a7c68b / 9fe964d7 | — |
| S81ST_tstar_fh field_hard__omni es1 | OK | 2026-10-27_19-29-43 | f1a7c68b / 9fe964d7 | — |
| S81ST_tstar_fh field_hard__omni es2 | OK | 2026-10-28_04-32-25 | f1a7c68b / 9fe964d7 | — |
