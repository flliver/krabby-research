# Stand height -- K1-K6 read (PLAN.md H7)

Generated 2026-11-28T01:45:41-05:00 by `scripts/sh_read.py` (sha256 c10c738d0cde; CPU, read-only). Env seeds es1, es2; height rows hwalkstop__omni -> ['K1', 'K4', 'K6'], hraise__omni -> ['K2', 'K4']. Statistics as pinned in the module docstring.

**Control table: 1 / 6 cells land, 0 mismatch(es), 5 pending. Exit 3.**

**R_h stand-up premise (sh_table_core.rh_floor: STOOD >= 0.9 and falls <= 1 per 100 on each gated top ['table_0p635'] pooled over the gated poses ['knee_folded', 'random']; the reported cells are listed, never a miss):** no miss read

**K3 cells:** GATED (2; the K3 line and the R_h floor read these only): table_0p635__knee_folded, table_0p635__random. REPORTED (6; run and read, never gated): table_0p4572__knee_folded, table_0p4572__random, table_0p6985__knee_folded, table_0p6985__random, table_0p762__knee_folded, table_0p762__random.

**K3 stand checkpoints (the one-checkpoint rule reads the gated cells only):**

- SH_HW_d76f9f50_sh_s19 es1: gated cells' stand checkpoint ['71c24ec10a8a']; reported cells' ['71c24ec10a8a']
- SH_HW_d76f9f50_sh_s19 es2: gated cells' stand checkpoint ['71c24ec10a8a']; reported cells' ['71c24ec10a8a']

**h_max re-check (R_h top bin 1.152-1.289):** n/a -- foot-load six-leg mean |F_hip| 1144 N vs cap 2000 N (PD reading 1589 N, 36447 rows, mean h 1.212 m)
  Reported beside it (not the decision statistic): within 0.02 m of h_max, 1267 N (PD 1410 N, 16365 rows).

## Heads

| head | K1 | K2 | K3 | K4 | K5 | K6 | all PASS |
|---|---|---|---|---|---|---|---|
| SH_HW_d76f9f50_sh_s19 | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | False |

- SH_HW_d76f9f50_sh_s19: residual deadband 0.25 (one per head; absent record = 0); trained at 0.25 (null = not recorded)

## Gates

| gate | role | expected | observed | lands | values |
|---|---|---|---|---|---|
| K1 TRACKING | R_h | PASS | PENDING | pending: PENDING | median es1 0.006435; p90 es1 0.009966; median es1 0.003429; p90 es1 0.006582; median es1 0.003312; p90 es1 0.00642; median es1 0.001806; p90 es1 0.005249; median es1 0.006694; p90 es1 0.0114; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ? |
| K1 TRACKING | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | median es1 0.006141; **p90 es1 0.05263 (line 0.04)**; median es1 0.002727; p90 es1 0.006924; median es1 0.004178; p90 es1 0.01014; median es1 0.003827; p90 es1 0.007512; median es1 0.005663; p90 es1 0.008956; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ? |
| K2 RAISE / LOWER | R_h | PASS | PENDING | pending: PENDING | reach es1 -1.13; stand falls es1 0; reach es2 ?; falls es2 ? |
| K2 RAISE / LOWER | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | **reach es1 0.083 (line 0)**; **stand falls es1 14 (line 1)**; reach es2 ?; falls es2 ? |
| K3 STAND-UP | R_h | PASS | PASS | yes | stood tables es1 1; falls tables es1 0; stood tables es2 1; falls tables es2 0 |
| K3 STAND-UP | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | **stood tables es1 0.76 (line 0.9396)**; falls tables es1 0; **stood tables es2 0.765 (line 0.94)**; falls tables es2 0 |
| K4 RESTORE + HAND-BACK | R_h | PASS | PENDING | pending: PENDING | miss es1 0; exit falls es1 0; onset es1 -1.302; miss es2 ?; exit falls es2 ?; onset es2 ? |
| K4 RESTORE + HAND-BACK | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | **miss es1 544 (line 1)**; exit falls es1 1; **onset es1 1.372 (line 0)**; miss es2 ?; exit falls es2 ?; onset es2 ? |
| K5 NON-REGRESSION @1.064 | R_h | PASS | PENDING | pending: PENDING | G1 ?; G2 ?; G3 ?; G4 ?; G5 ? |
| K5 NON-REGRESSION @1.064 | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | **G1 FAIL (line PASS)**; **G2 FAIL (line PASS)**; G3 ?; **G4 FAIL (line PASS)**; G5 ? |
| K6 HOMING + STILLNESS | R_h | PASS | PENDING | pending: PENDING | homed es1 0.91; settled es1 1; homed es1 0.97; settled es1 0.97; homed es1 1; settled es1 1; homed es1 1; settled es1 1; homed es1 1; settled es1 1; still steps es1 0.1293; still taps es1 0.1478; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; still steps es2 ?; still taps es2 ? |
| K6 HOMING + STILLNESS | SH_HW_d76f9f50_sh_s19 | -- | FAIL | head | **homed es1 0 (line 0.86)**; **settled es1 0 (line 0.95)**; **homed es1 0 (line 0.92)**; **settled es1 0.01031 (line 0.92)**; **homed es1 0 (line 0.95)**; **settled es1 0.01 (line 0.95)**; **homed es1 0 (line 0.95)**; **settled es1 0 (line 0.95)**; **homed es1 0 (line 0.95)**; **settled es1 0 (line 0.95)**; **still steps es1 3.788 (line 0.5)**; **still taps es1 1.799 (line 1)**; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; still steps es2 ?; still taps es2 ? |

## Pending

- K1 TRACKING x R_h: PENDING -- median bin0 es2 <= 0.02; p90 bin0 es2 <= 0.04; median bin1 es2 <= 0.02; p90 bin1 es2 <= 0.04; median bin2 es2 <= 0.02; p90 bin2 es2 <= 0.04; median bin3 es2 <= 0.02; p90 bin3 es2 <= 0.04; median bin4 es2 <= 0.02; p90 bin4 es2 <= 0.04
- K2 RAISE / LOWER x R_h: PENDING -- time-to-2cm excess p90 es2 <= 0 s; stand falls es2 <= max(1, R_h's)
- K4 RESTORE + HAND-BACK x R_h: PENDING -- miss es2 <= max(1, R_h's); exit falls es2 <= max(1, R_h's); onset excess p90 es2 <= 0 s
- K5 NON-REGRESSION @1.064 x R_h: PENDING -- G1 STILL; G2 HOMED; G3 FALLS; G4 WALLS; G5 HANDOVER
- K6 HOMING + STILLNESS x R_h: PENDING -- homed share bin0 es2 >= R_h's - max(0.05, 2 SE); settled share bin0 es2 >= R_h's - max(0.05, 2 SE); homed share bin1 es2 >= R_h's - max(0.05, 2 SE); settled share bin1 es2 >= R_h's - max(0.05, 2 SE); homed share bin2 es2 >= R_h's - max(0.05, 2 SE); settled share bin2 es2 >= R_h's - max(0.05, 2 SE); 

## INVALID cells

- none

## Forces per height bin (reported; foot-load statics = the cap statistic, PD torque alongside)

| role | bin | rows | h_meas | F_hip 6-leg mean foot-load (N) | p90 | PD reading (N) | worst hip leg (foot-load) | F_knee foot-load / PD (N) | over cap |
|---|---|---|---|---|---|---|---|---|---|
| R_h | 0.602-0.739 | 43205 | 0.6685 | 707.7 | 748.5 | 954.3 | ML 792.1 | 182.9 / 645.1 | False |
| R_h | 0.739-0.877 | 37392 | 0.7982 | 775.3 | 842.3 | 1201 | ML 869.9 | 325.3 / 758.9 | False |
| R_h | 0.877-1.014 | 39921 | 0.9387 | 860.5 | 930.8 | 1532 | ML 940.9 | 351.1 / 553.6 | False |
| R_h | 1.014-1.152 | 35888 | 1.098 | 999.1 | 1065 | 1874 | ML 1208 | 286.5 / 583.3 | False |
| R_h | 1.152-1.289 | 36447 | 1.212 | 1144 | 1286 | 1589 | RR 1228 | 206.1 / 675.9 | False |
| R_h | outside [h_min, h_max] | 4248 | 1.296 | 1295 | 1343 | 1364 | MR 1410 | 70.85 / 561.7 | False |
| SH_HW_d76f9f50_sh_s19 | 0.602-0.739 | 19888 | 0.6907 | 723.9 | 787.5 | 922.4 | ML 915.1 | 257.8 / 833.1 | False |
| SH_HW_d76f9f50_sh_s19 | 0.739-0.877 | 7493 | 0.8193 | 768.7 | 828.9 | 969.9 | MR 1083 | 388.3 / 768.1 | False |
| SH_HW_d76f9f50_sh_s19 | 0.877-1.014 | 4962 | 0.9779 | 866.3 | 932.4 | 1122 | MR 1126 | 397.9 / 681 | False |
| SH_HW_d76f9f50_sh_s19 | 1.014-1.152 | 9812 | 1.089 | 1002 | 1082 | 1334 | FL 1187 | 347.4 / 716.5 | False |
| SH_HW_d76f9f50_sh_s19 | 1.152-1.289 | 37177 | 1.219 | 1176 | 1312 | 1393 | ML 1321 | 211.7 / 651.7 | False |
| SH_HW_d76f9f50_sh_s19 | outside [h_min, h_max] | 836 | 1.297 | 1310 | 1394 | 1194 | FR 1736 | 99.47 / 816.2 | False |

## Reads

- R_h es1 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19_sd/stand/main/phase2/lr/SH_RH_HW_d76f9f50/hwalkstop__omni/seed001/2026-11-28_05-28-30`
- R_h es1 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19_sd/stand/main/phase2/lr/SH_RH_HW_d76f9f50/hraise__omni/seed001/2026-11-28_05-35-13`
- R_h es2 hwalkstop__omni: missing `None`
- R_h es2 hraise__omni: missing `None`
- SH_HW_d76f9f50_sh_s19 es1 hwalkstop__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19_sd/stand/main/phase2/lr/SH_HW_d76f9f50_sh_s19/hwalkstop__omni/seed001/2026-11-28_06-14-32`
- SH_HW_d76f9f50_sh_s19 es1 hraise__omni: ok `/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/hw1124_H19_sd/stand/main/phase2/lr/SH_HW_d76f9f50_sh_s19/hraise__omni/seed001/2026-11-28_06-21-32`
- SH_HW_d76f9f50_sh_s19 es2 hwalkstop__omni: missing `None`
- SH_HW_d76f9f50_sh_s19 es2 hraise__omni: missing `None`

Full per-clause values, per-bin reads and stamp paths: the JSON.
