# Stand height -- K1-K6 read (PLAN.md H7)

Generated 2026-11-27T23:20:33-05:00 by `scripts/sh_read.py` (sha256 c10c738d0cde; CPU, read-only). Env seeds es1, es2; height rows hwalkstop__omni -> ['K1', 'K4', 'K6'], hraise__omni -> ['K2', 'K4']. Statistics as pinned in the module docstring.

**Control table: 0 / 6 cells land, 1 mismatch(es), 5 pending. Exit 4.**

**Mismatches (step 4: STOP, notify, ask):**

- K3 STAND-UP x R_h (R_h (height-aware R)): INVALID (a listed cell cannot be read)

**R_h stand-up premise (sh_table_core.rh_floor: STOOD >= 0.9 and falls <= 1 per 100 on each gated top ['table_0p635'] pooled over the gated poses ['knee_folded', 'random']; the reported cells are listed, never a miss):** MISS in es1 top table_0p635

**K3 cells:** GATED (2; the K3 line and the R_h floor read these only): table_0p635__knee_folded, table_0p635__random. REPORTED (6; run and read, never gated): table_0p4572__knee_folded, table_0p4572__random, table_0p6985__knee_folded, table_0p6985__random, table_0p762__knee_folded, table_0p762__random.

**K3 stand checkpoints (the one-checkpoint rule reads the gated cells only):**

- SH_T4F19_sh_s19 es1: gated cells' stand checkpoint ['c12692343fcc']; reported cells' ['c12692343fcc']
- SH_T4F19_sh_s19 es2: gated cells' stand checkpoint ['c12692343fcc']; reported cells' ['c12692343fcc']

**h_max re-check (R_h top bin 1.152-1.289):** n/a
  Reported beside it (not the decision statistic): within 0.02 m of h_max, -- N (PD -- N, 0 rows).
  **FLAG** AT_H_MAX_NO_ROWS: no settled R_h row within 0.02 m of h_max 1.289

## Heads

| head | K1 | K2 | K3 | K4 | K5 | K6 | all PASS |
|---|---|---|---|---|---|---|---|
| SH_T4F19_sh_s19 | PENDING | PENDING | INVALID | PENDING | PENDING | PENDING | False |

- SH_T4F19_sh_s19: residual deadband 0.25 (one per head; absent record = 0); trained at None (null = not recorded)

## Gates

| gate | role | expected | observed | lands | values |
|---|---|---|---|---|---|
| K1 TRACKING | R_h | PASS | PENDING | pending: PENDING | median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ? |
| K1 TRACKING | SH_T4F19_sh_s19 | -- | PENDING | head | median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es1 ?; p90 es1 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ?; median es2 ?; p90 es2 ? |
| K2 RAISE / LOWER | R_h | PASS | PENDING | pending: PENDING | reach es1 ?; falls es1 ?; reach es2 ?; falls es2 ? |
| K2 RAISE / LOWER | SH_T4F19_sh_s19 | -- | PENDING | head | reach es1 ?; falls es1 ?; reach es2 ?; falls es2 ? |
| K3 STAND-UP | R_h | PASS | INVALID | NO: INVALID (a listed cell cannot be read) | stood tables es1 0.965; falls tables es1 2; stood tables es2 0.96; falls tables es2 1 |
| K3 STAND-UP | SH_T4F19_sh_s19 | -- | INVALID | head | stood tables es1 0.98; falls tables es1 0.5; stood tables es2 0.965; falls tables es2 1 |
| K4 RESTORE + HAND-BACK | R_h | PASS | PENDING | pending: PENDING | miss es1 ?; exit falls es1 ?; onset es1 ?; miss es2 ?; exit falls es2 ?; onset es2 ? |
| K4 RESTORE + HAND-BACK | SH_T4F19_sh_s19 | -- | PENDING | head | miss es1 ?; exit falls es1 ?; onset es1 ?; miss es2 ?; exit falls es2 ?; onset es2 ? |
| K5 NON-REGRESSION @1.064 | R_h | PASS | PENDING | pending: PENDING | G1 ?; G2 ?; G3 ?; G4 ?; G5 ? |
| K5 NON-REGRESSION @1.064 | SH_T4F19_sh_s19 | -- | PENDING | head | G1 ?; G2 ?; G3 ?; G4 ?; G5 ? |
| K6 HOMING + STILLNESS | R_h | PASS | PENDING | pending: PENDING | homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; still steps es1 ?; still taps es1 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; still steps es2 ?; still taps es2 ? |
| K6 HOMING + STILLNESS | SH_T4F19_sh_s19 | -- | PENDING | head | homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; homed es1 ?; settled es1 ?; still steps es1 ?; still taps es1 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; homed es2 ?; settled es2 ?; still steps es2 ?; still taps es2 ? |

## Pending

- K1 TRACKING x R_h: PENDING -- median bin0 es1 <= 0.02; p90 bin0 es1 <= 0.04; median bin1 es1 <= 0.02; p90 bin1 es1 <= 0.04; median bin2 es1 <= 0.02; p90 bin2 es1 <= 0.04; median bin3 es1 <= 0.02; p90 bin3 es1 <= 0.04; median bin4 es1 <= 0.02; p90 bin4 es1 <= 0.04; median bin0 es2 <= 0.02; p90 bin0 es2 <= 0.04; median bin1 es2 <=
- K2 RAISE / LOWER x R_h: PENDING -- time-to-2cm excess p90 es1 <= 0 s; stand falls es1 <= max(1, R_h's); time-to-2cm excess p90 es2 <= 0 s; stand falls es2 <= max(1, R_h's)
- K4 RESTORE + HAND-BACK x R_h: PENDING -- miss es1 <= max(1, R_h's); exit falls es1 <= max(1, R_h's); onset excess p90 es1 <= 0 s; miss es2 <= max(1, R_h's); exit falls es2 <= max(1, R_h's); onset excess p90 es2 <= 0 s
- K5 NON-REGRESSION @1.064 x R_h: PENDING -- G1 STILL; G2 HOMED; G3 FALLS; G4 WALLS; G5 HANDOVER
- K6 HOMING + STILLNESS x R_h: PENDING -- homed share bin0 es1 >= R_h's - max(0.05, 2 SE); settled share bin0 es1 >= R_h's - max(0.05, 2 SE); homed share bin1 es1 >= R_h's - max(0.05, 2 SE); settled share bin1 es1 >= R_h's - max(0.05, 2 SE); homed share bin2 es1 >= R_h's - max(0.05, 2 SE); settled share bin2 es1 >= R_h's - max(0.05, 2 SE); 

## INVALID cells

- K3 x R_h: [R_h] es1: /home/nickmagus/krabby/krabby-research/parkour/logs/videos/sh_table/2026-10-13_21-59-02_full/stats_r_h_s1__table_0p635__knee_folded.json: plant 'A15+B' (meta.plant; absent = A15+B), the run plant is 'A15+B_hw1124'; [R_h] es1: /home/nickmagus/krabby/krabby-research/parkour/logs/videos/sh_table/2026-10-13_21-59-02_full/stats_r_h_s1__table_0p635__random.json: plant 'A15+B' (meta.plant; abs
- K3 x SH_T4F19_sh_s19: [SH_T4F19_sh_s19] es1: /home/nickmagus/krabby/krabby-research/parkour/logs/videos/sh_table/2026-10-23_18-59-15_full/stats_stand_net_s1__table_0p635__knee_folded.json: plant 'A15+B' (meta.plant; absent = A15+B), the run plant is 'A15+B_hw1124'; [SH_T4F19_sh_s19] es1: /home/nickmagus/krabby/krabby-research/parkour/logs/videos/sh_table/2026-10-23_18-59-15_full/stats_stand_net_s1__table_0p635__random.

## Forces per height bin (reported; foot-load statics = the cap statistic, PD torque alongside)

| role | bin | rows | h_meas | F_hip 6-leg mean foot-load (N) | p90 | PD reading (N) | worst hip leg (foot-load) | F_knee foot-load / PD (N) | over cap |
|---|---|---|---|---|---|---|---|---|---|

## Reads

- R_h es1 hwalkstop__omni: missing `None`
- R_h es1 hraise__omni: missing `None`
- R_h es2 hwalkstop__omni: missing `None`
- R_h es2 hraise__omni: missing `None`
- SH_T4F19_sh_s19 es1 hwalkstop__omni: missing `None`
- SH_T4F19_sh_s19 es1 hraise__omni: missing `None`
- SH_T4F19_sh_s19 es2 hwalkstop__omni: missing `None`
- SH_T4F19_sh_s19 es2 hraise__omni: missing `None`

Full per-clause values, per-bin reads and stamp paths: the JSON.
