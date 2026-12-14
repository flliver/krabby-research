# Stand height -- K1-K6 read (PLAN.md H7)

Generated 2026-11-29T19:34:30-05:00 by `scripts/sh_read.py` (sha256 c10c738d0cde; CPU, read-only). Env seeds es1, es2; height rows hwalkstop__omni -> ['K1', 'K4', 'K6'], hraise__omni -> ['K2', 'K4']. Statistics as pinned in the module docstring.

**Control table: 6 / 6 cells land, 0 mismatch(es), 0 pending. Exit 3.**

**R_h stand-up premise (sh_table_core.rh_floor: STOOD >= 0.9 and falls <= 1 per 100 on each gated top ['table_0p635'] pooled over the gated poses ['knee_folded', 'random']; the reported cells are listed, never a miss):** no miss read

**K3 cells:** GATED (2; the K3 line and the R_h floor read these only): table_0p635__knee_folded, table_0p635__random. REPORTED (6; run and read, never gated): table_0p4572__knee_folded, table_0p4572__random, table_0p6985__knee_folded, table_0p6985__random, table_0p762__knee_folded, table_0p762__random.

**K3 stand checkpoints (the one-checkpoint rule reads the gated cells only):**

- SHZS_RT_6d1f29be es1: gated cells' stand checkpoint ['6f8b558e1eda']; reported cells' ['6f8b558e1eda']
- SHZS_RT_6d1f29be es2: gated cells' stand checkpoint ['6f8b558e1eda']; reported cells' ['6f8b558e1eda']

**h_max re-check (R_h top bin 1.152-1.289):** n/a -- foot-load six-leg mean |F_hip| 1157 N vs cap 2000 N (PD reading 1463 N, 79216 rows, mean h 1.219 m)
  Reported beside it (not the decision statistic): within 0.02 m of h_max, 1278 N (PD 1526 N, 42698 rows).

## Heads

| head | K1 | K2 | K3 | K4 | K5 | K6 | all PASS |
|---|---|---|---|---|---|---|---|
| SHZS_RT_6d1f29be | PASS | PASS | PASS | PASS | INVALID | FAIL | False |

- SHZS_RT_6d1f29be: residual deadband 0.25 (one per head; absent record = 0); trained at 0.25 (null = not recorded)

## Gates

| gate | role | expected | observed | lands | values |
|---|---|---|---|---|---|
| K1 TRACKING | R_h | PASS | PASS | yes | median es1 0.005657; p90 es1 0.009578; median es1 0.003685; p90 es1 0.006342; median es1 0.001903; p90 es1 0.00481; median es1 0.002128; p90 es1 0.00654; median es1 0.006378; p90 es1 0.01015; median es2 0.005641; p90 es2 0.01047; median es2 0.004201; p90 es2 0.00709; median es2 0.002494; p90 es2 0.004894; median es2 0.002643; p90 es2 0.005835; median es2 0.006263; p90 es2 0.009867 |
| K1 TRACKING | SHZS_RT_6d1f29be | -- | PASS | head | median es1 0.006023; p90 es1 0.009996; median es1 0.003037; p90 es1 0.006336; median es1 0.002553; p90 es1 0.006013; median es1 0.00253; p90 es1 0.006022; median es1 0.005869; p90 es1 0.009297; median es2 0.006295; p90 es2 0.01041; median es2 0.002776; p90 es2 0.005938; median es2 0.003256; p90 es2 0.007123; median es2 0.002133; p90 es2 0.005512; median es2 0.005637; p90 es2 0.00938 |
| K2 RAISE / LOWER | R_h | PASS | PASS | yes | reach es1 -1.145; stand falls es1 0; reach es2 -1.145; stand falls es2 0 |
| K2 RAISE / LOWER | SHZS_RT_6d1f29be | -- | PASS | head | reach es1 -1.13; stand falls es1 0; reach es2 -1.13; stand falls es2 0 |
| K3 STAND-UP | R_h | PASS | PASS | yes | stood tables es1 1; falls tables es1 0; stood tables es2 1; falls tables es2 0 |
| K3 STAND-UP | SHZS_RT_6d1f29be | -- | PASS | head | stood tables es1 1; falls tables es1 0; stood tables es2 1; falls tables es2 0 |
| K4 RESTORE + HAND-BACK | R_h | PASS | PASS | yes | miss es1 0; exit falls es1 0; onset es1 -1.283; miss es2 0; exit falls es2 0; onset es2 -1.283 |
| K4 RESTORE + HAND-BACK | SHZS_RT_6d1f29be | -- | PASS | head | miss es1 1; exit falls es1 0; onset es1 -1.263; miss es2 0; exit falls es2 0; onset es2 -1.282 |
| K5 NON-REGRESSION @1.064 | R_h | PASS | PASS | yes | G1 PASS; G2 PASS; G3 PASS; G4 PASS; G5 PASS |
| K5 NON-REGRESSION @1.064 | SHZS_RT_6d1f29be | -- | INVALID | head | G1 PASS; G2 PASS; G3 PASS; **G4 FAIL (line PASS)**; **G5 FAIL (line PASS)** |
| K6 HOMING + STILLNESS | R_h | PASS | PASS | yes | homed es1 0.895; settled es1 1; homed es1 1; settled es1 1; homed es1 1; settled es1 1; homed es1 1; settled es1 1; homed es1 1; settled es1 1; still steps es1 0.1626; still taps es1 0.1336; homed es2 0.92; settled es2 1; homed es2 1; settled es2 1; homed es2 0.99; settled es2 0.99; homed es2 1; settled es2 1; homed es2 1; settled es2 1; still steps es2 0.1591; still taps es2 0.1649 |
| K6 HOMING + STILLNESS | SHZS_RT_6d1f29be | -- | FAIL | head | homed es1 0.84; settled es1 1; homed es1 1; settled es1 1; homed es1 1; settled es1 1; homed es1 0.99; settled es1 1; homed es1 1; settled es1 1; still steps es1 0.1535; still taps es1 0.1653; **homed es2 0.855 (line 0.8571)**; settled es2 1; homed es2 1; settled es2 1; homed es2 1; settled es2 1; homed es2 0.98; settled es2 0.99; homed es2 1; settled es2 1; still steps es2 0.1533; still taps es2 0.1967 |

## Pending

- none

## INVALID cells

- K5 x SHZS_RT_6d1f29be: SHZS_RT_6d1f29bez suite@1: p2r_mode.s1_checkpoint_sha256 6d1f29be8bf4 != REFS a3b201c15c9b; SHZS_RT_6d1f29bez suite@2: p2r_mode.s1_checkpoint_sha256 6d1f29be8bf4 != REFS a3b201c15c9b; SHZS_RT_6d1f29bez walkstop__omni@1: p2r_mode.s1_checkpoint_sha256 6d1f29be8bf4 != REFS a3b201c15c9b; SHZS_RT_6d1f29bez walkstop__omni@2: p2r_mode.s1_checkpoint_sha256 6d1f29be8bf4 != REFS a3b201c15c9b; SHZS_RT_6d1f29

## Forces per height bin (reported; foot-load statics = the cap statistic, PD torque alongside)

| role | bin | rows | h_meas | F_hip 6-leg mean foot-load (N) | p90 | PD reading (N) | worst hip leg (foot-load) | F_knee foot-load / PD (N) | over cap |
|---|---|---|---|---|---|---|---|---|---|
| R_h | 0.602-0.739 | 82443 | 0.6689 | 709.1 | 751.6 | 975.4 | MR 788.8 | 181.3 / 673.3 | False |
| R_h | 0.739-0.877 | 78118 | 0.8009 | 777.1 | 829.7 | 1213 | ML 875.9 | 327.5 / 737.6 | False |
| R_h | 0.877-1.014 | 82159 | 0.9366 | 866.3 | 935.6 | 1492 | MR 987.6 | 358.5 / 693 | False |
| R_h | 1.014-1.152 | 69018 | 1.101 | 1018 | 1086 | 1939 | MR 1187 | 280.5 / 613.7 | False |
| R_h | 1.152-1.289 | 79216 | 1.219 | 1157 | 1293 | 1463 | ML 1255 | 207.7 / 764.6 | False |
| R_h | outside [h_min, h_max] | 10927 | 1.294 | 1309 | 1367 | 1619 | MR 1556 | 56.28 / 495.6 | False |
| SHZS_RT_6d1f29be | 0.602-0.739 | 82739 | 0.6708 | 711.3 | 754.8 | 973.2 | MR 799.4 | 183.7 / 632.4 | False |
| SHZS_RT_6d1f29be | 0.739-0.877 | 69048 | 0.8011 | 787.5 | 862.1 | 1183 | MR 840.3 | 333.8 / 764.4 | False |
| SHZS_RT_6d1f29be | 0.877-1.014 | 74305 | 0.9383 | 883.6 | 965.9 | 1538 | MR 1003 | 354.1 / 645.4 | False |
| SHZS_RT_6d1f29be | 1.014-1.152 | 63590 | 1.1 | 1017 | 1086 | 1805 | MR 1157 | 292.8 / 620.7 | False |
| SHZS_RT_6d1f29be | 1.152-1.289 | 88714 | 1.219 | 1177 | 1320 | 1761 | MR 1331 | 182.3 / 670.4 | False |
| SHZS_RT_6d1f29be | outside [h_min, h_max] | 8431 | 1.293 | 1318 | 1365 | 1505 | MR 1527 | 65.03 / 548.3 | False |

## Reads

- R_h es1 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SH_RH_HW_a3b201c1/hwalkstop__omni/seed001/2026-11-29_13-46-31`
- R_h es1 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SH_RH_HW_a3b201c1/hraise__omni/seed001/2026-11-29_13-59-59`
- R_h es2 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SH_RH_HW_a3b201c1/hwalkstop__omni/seed002/2026-11-29_13-53-15`
- R_h es2 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SH_RH_HW_a3b201c1/hraise__omni/seed002/2026-11-29_14-04-25`
- SHZS_RT_6d1f29be es1 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SHZS_RT_6d1f29be/hwalkstop__omni/seed001/2026-11-29_23-24-08`
- SHZS_RT_6d1f29be es1 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SHZS_RT_6d1f29be/hraise__omni/seed001/2026-11-29_23-38-05`
- SHZS_RT_6d1f29be es2 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SHZS_RT_6d1f29be/hwalkstop__omni/seed002/2026-11-29_23-31-07`
- SHZS_RT_6d1f29be es2 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/SHZS_RT_6d1f29be/hraise__omni/seed002/2026-11-29_23-42-37`

Full per-clause values, per-bin reads and stamp paths: the JSON.
