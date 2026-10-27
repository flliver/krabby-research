# Floor-strike probe (PLAN step 9) -- read of `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2`

## Definitions (read these first)

- **TERRAIN clearance is VERTICAL only** ('directly below'): for a point of the camera envelope, its z minus the z of the terrain surface straight below it (a world-down cast on the run's terrain mesh; inside the stand-net table's footprint, the higher of that and the table top). A surface that is not under a point does not count: a camera moving sideways into a wall, a block face or the table side (a horizontal approach) is NOT measured.
- **corner** = the Isaac recorder's value: the min over the envelope's convex-hull corners. Exact for the lowest point, but blind to a terrain edge under the envelope between corners. **dense** = the min over every sampled envelope point (floor_dense.py), cast for every pair whose rigorous lower bound is below 60 mm, every table-row pair whose footprint crosses the table edge, and every part-b pair; pairs not cast are guaranteed >= 60 mm (their corner value is shown, an upper bound). **All strike / near counts use the dense value.**
- **Negative terrain values are protrusion depth**: the camera has no collider, so the envelope passes into the surface instead of being stopped. A strike is a value <= 0 mm. A body resting on a strike counts every step, so step counts are information only; the verdict is per EPISODE / CELL (first-strike time, max protrusion).
- **relief** = max - min of the terrain z under the dense points (the terrain range inside the envelope footprint). Part b flags a cell (`*`) when the relief at its min-clearance state is >= the margin being judged = |min dense clearance| (the cell's distance from the 0-mm strike line: the protrusion depth of a strike, the clearance of a pass). A flagged verdict could flip on flat ground (a strike may be a bump's, a pass may owe its margin to a dip): it is the terrain's as much as the pose's. The drop tiles are not flat (`floor_range_m` per cell in floor_b.json = the terrain range under the whole robot at the start).
- **Leg contact = <= 3 mm UNSIGNED** distance from the sampled envelope points to the leg-link meshes (an intersecting leg reads ~0-2.8 mm, never < 0). Leg values >= the cut (150 mm) are censored (`>=`).
- **Sampling caveat (as probe_cpu clearance_dense)**: the envelope is SAMPLED, not solid -- the box surface on a <= 4 mm grid; the 10 mm bracket modelled as the box's surface samples projected onto the mount plane at 0 and 5 mm (two layers; the bracket's real shape is not specified); S4's 80 mm post as a 20 x 20 mm column (a GUESS). A feature between samples can be missed by up to about the grid spacing x the local slope (<= ~4 mm); leg distances carry the 2.8 mm half-diagonal. The corners are exact hull vertices (the lowest point is exact).
- n<10 = below 10 mm. (eps) = episodes / cells with at least one such step.

## Checks

- dense-recheck self-test (floor_dense.py --selftest; synthetic block edge under a tilted envelope, 17577 corner-clear cases found): first: S2|hwright|t10|p50 corner 14.329 mm -> dense -5.0 mm (selected True); largest_corner_clearance: S4|hwleft|t0|p40 corner 57.032 mm -> dense -5.0 mm (selected True); table_edge: S2|hwright|t10|p50 corner 14.329 mm -> dense -5.0 mm (selected True) -- PASS
- [full_20261027T081458Z_a2] part a: FK vs body_pos_w max 0.0148 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0033 / 0.0033 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.038 mm
  - part a dense terrain: 2024 / 16735872 pairs cast (9.84e+05 rays, 0.1 s; c_min<screen 1152, bound-only 872, table-edge-only 0); dense <= corner PASS (max excess 0.001 mm); corner -> dense max correction 3.81 mm, 177 pairs > 1 mm, 0 > 10 mm; steps <= 0 corner 500 -> dense 500, < 10 mm 548 -> 548; every pair not cast >= 60.16 mm (bound)

## Part a (100 episodes, 348664 states)

crab_failure triggers held 250 steps: 19 ended, 1 open at close; test trigger step None. Replay vs the recorded stamp: {"recorded": "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed002/2026-10-23_16-26-55", "steps_compared": 337089, "max_abs_root_pos_m": 1.1080741882324219, "max_abs_joint_pos_rad": 4.051865100860596, "bitwise": false, "envs_diverging": 99, "earliest_divergence_k": 1206}

### a / all_real

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 192.9 | 192.9 | 298.4 | 933.0 | 0 (0) | 0 (0) | 80.2 | 84.1 | 88.0 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 221.8 | 221.8 | 293.2 | 959.6 | 0 (0) | 0 (0) | 80.7 | 84.3 | 87.0 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 194.1 | 194.1 | 300.3 | 935.2 | 0 (0) | 0 (0) | 82.6 | 86.5 | 90.5 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 222.0 | 222.0 | 294.7 | 962.6 | 0 (0) | 0 (0) | 83.0 | 86.8 | 89.5 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 194.0 | 194.0 | 297.4 | 932.4 | 0 (0) | 0 (0) | 82.3 | 86.3 | 90.3 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 221.8 | 221.8 | 292.5 | 959.4 | 0 (0) | 0 (0) | 82.7 | 86.5 | 89.3 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 195.4 | 195.4 | 300.2 | 934.9 | 0 (0) | 0 (0) | 81.1 | 85.0 | 89.0 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 223.6 | 223.6 | 294.5 | 961.7 | 0 (0) | 0 (0) | 81.6 | 85.3 | 88.0 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 178.6 | 178.6 | 427.3 | 806.0 | 0 (0) | 0 (0) | 80.2 | 84.1 | 88.0 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 275.3 | 275.3 | 420.6 | 834.5 | 0 (0) | 0 (0) | 80.7 | 84.3 | 87.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 179.7 | 179.7 | 427.4 | 806.0 | 0 (0) | 0 (0) | 80.8 | 84.7 | 88.7 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 273.4 | 273.4 | 420.8 | 835.1 | 0 (0) | 0 (0) | 81.2 | 84.9 | 87.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 179.9 | 179.9 | 425.9 | 804.9 | 0 (0) | 0 (0) | 80.8 | 84.7 | 88.7 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 272.9 | 272.9 | 419.5 | 833.8 | 0 (0) | 0 (0) | 81.2 | 84.9 | 87.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 180.2 | 180.2 | 424.6 | 804.0 | 0 (0) | 0 (0) | 81.2 | 85.1 | 89.1 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 272.6 | 272.6 | 418.6 | 832.6 | 0 (0) | 0 (0) | 81.7 | 85.3 | 88.1 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 194.0 | 194.0 | 458.6 | 761.7 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.6 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 301.6 | 301.6 | 467.6 | 786.6 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.5 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 194.8 | 194.8 | 458.0 | 759.9 | 0 (0) | 0 (0) | 122.5 | 122.9 | 123.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 301.8 | 301.8 | 467.9 | 784.2 | 0 (0) | 0 (0) | 122.6 | 122.9 | 123.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 195.3 | 195.3 | 458.0 | 762.4 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 301.6 | 301.6 | 467.9 | 786.2 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 195.9 | 195.9 | 458.0 | 764.9 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 301.6 | 301.6 | 467.9 | 789.0 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 332.0 | 332.0 | 453.7 | 781.4 | 0 (0) | 0 (0) | 97.1 | 97.6 | 98.2 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 332.1 | 332.1 | 466.9 | 799.3 | 0 (0) | 0 (0) | 97.1 | 97.1 | 97.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 332.1 | 332.1 | 453.8 | 779.2 | 0 (0) | 0 (0) | 97.5 | 98.1 | 98.7 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 331.9 | 331.9 | 467.1 | 797.2 | 0 (0) | 0 (0) | 97.5 | 97.6 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 332.1 | 332.1 | 453.8 | 777.5 | 0 (0) | 0 (0) | 98.4 | 99.0 | 99.5 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 331.8 | 331.8 | 467.4 | 795.7 | 0 (0) | 0 (0) | 98.4 | 98.4 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 324.5 | 324.5 | 457.3 | 699.3 | 0 (0) | 0 (0) | 20.4 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 325.6 | 325.6 | 463.7 | 719.9 | 0 (0) | 0 (0) | 20.5 | 20.7 | 21.2 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 324.4 | 324.4 | 457.3 | 697.0 | 0 (0) | 0 (0) | 20.9 | 21.5 | 22.0 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 325.4 | 325.4 | 463.7 | 717.4 | 0 (0) | 0 (0) | 20.9 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 324.5 | 324.5 | 457.3 | 695.4 | 0 (0) | 0 (0) | 21.6 | 22.3 | 22.8 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 325.3 | 325.3 | 463.7 | 715.9 | 0 (0) | 0 (0) | 21.7 | 21.9 | 22.4 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 65.5 | 65.5 | 421.4 | 796.7 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -36.4 | -36.4 | 297.8 | 833.2 | 37 (1) | 40 (1) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 66.4 | 66.4 | 422.8 | 798.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -36.4 | -36.4 | 298.7 | 834.7 | 37 (1) | 40 (1) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -20.9 | -19.8 | 164.2 | 1045.7 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -38.5 | -38.5 | 82.6 | 1087.2 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -20.8 | -19.6 | 165.6 | 1047.0 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -38.5 | -38.5 | 83.8 | 1088.6 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 176.5 | 176.5 | 193.1 | 1034.5 | 0 (0) | 0 (0) | 77.2 | 81.6 | 86.0 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 164.3 | 164.3 | 185.5 | 1058.5 | 0 (0) | 0 (0) | 77.7 | 81.8 | 84.9 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -20.6 | -19.4 | 163.7 | 1044.8 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -38.0 | -38.0 | 82.3 | 1086.3 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a / walk

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 705.6 | 705.6 | 900.0 | 966.0 | 0 (0) | 0 (0) | 80.2 | 84.2 | 88.2 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 863.0 | 863.0 | 921.9 | 980.9 | 0 (0) | 0 (0) | 81.4 | 84.4 | 87.3 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 707.6 | 707.6 | 901.4 | 968.8 | 0 (0) | 0 (0) | 82.6 | 86.7 | 90.8 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 865.8 | 865.8 | 925.8 | 983.2 | 0 (0) | 0 (0) | 83.8 | 86.8 | 89.8 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 710.4 | 710.4 | 898.3 | 965.9 | 0 (0) | 0 (0) | 82.3 | 86.4 | 90.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 866.9 | 866.9 | 923.2 | 980.3 | 0 (0) | 0 (0) | 83.5 | 86.6 | 89.6 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 705.5 | 705.5 | 901.1 | 968.0 | 0 (0) | 0 (0) | 81.1 | 85.2 | 89.3 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 863.5 | 863.5 | 924.2 | 982.8 | 0 (0) | 0 (0) | 82.4 | 85.3 | 88.3 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 609.1 | 609.1 | 771.7 | 838.5 | 0 (0) | 0 (0) | 80.2 | 84.2 | 88.2 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 738.0 | 738.0 | 806.2 | 853.7 | 0 (0) | 0 (0) | 81.4 | 84.4 | 87.3 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 610.8 | 610.8 | 771.9 | 838.9 | 0 (0) | 0 (0) | 80.8 | 84.8 | 88.9 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 740.3 | 740.3 | 806.9 | 854.0 | 0 (0) | 0 (0) | 82.0 | 85.0 | 88.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 611.2 | 611.2 | 770.4 | 837.4 | 0 (0) | 0 (0) | 80.8 | 84.9 | 89.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 738.9 | 738.9 | 805.6 | 852.6 | 0 (0) | 0 (0) | 82.0 | 85.0 | 88.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 609.4 | 609.4 | 769.5 | 836.2 | 0 (0) | 0 (0) | 81.2 | 85.3 | 89.3 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 737.2 | 737.2 | 804.8 | 851.5 | 0 (0) | 0 (0) | 82.4 | 85.4 | 88.4 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 648.9 | 648.9 | 719.8 | 794.0 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.6 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 715.0 | 715.0 | 761.9 | 805.3 | 0 (0) | 0 (0) | 123.2 | 123.3 | 123.5 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 647.7 | 647.7 | 717.5 | 791.8 | 0 (0) | 0 (0) | 122.5 | 122.9 | 123.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 712.9 | 712.9 | 760.2 | 803.0 | 0 (0) | 0 (0) | 122.7 | 122.9 | 123.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 650.4 | 650.4 | 719.7 | 793.9 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 714.7 | 714.7 | 762.0 | 805.1 | 0 (0) | 0 (0) | 122.4 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 653.6 | 653.6 | 722.6 | 796.6 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 717.3 | 717.3 | 764.6 | 807.8 | 0 (0) | 0 (0) | 122.4 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 673.8 | 673.8 | 756.7 | 800.5 | 0 (0) | 0 (0) | 97.1 | 97.6 | 98.3 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 758.2 | 758.2 | 785.5 | 815.1 | 0 (0) | 0 (0) | 97.1 | 97.1 | 97.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 671.4 | 671.4 | 754.7 | 798.4 | 0 (0) | 0 (0) | 97.5 | 98.1 | 98.7 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 755.6 | 755.6 | 783.4 | 812.9 | 0 (0) | 0 (0) | 97.5 | 97.6 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 670.1 | 670.1 | 753.3 | 796.9 | 0 (0) | 0 (0) | 98.4 | 99.0 | 99.6 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 753.6 | 753.6 | 781.9 | 811.4 | 0 (0) | 0 (0) | 98.4 | 98.4 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 592.9 | 592.9 | 669.4 | 720.4 | 0 (0) | 0 (0) | 20.5 | 21.1 | 21.7 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 667.9 | 667.9 | 704.6 | 736.0 | 0 (0) | 0 (0) | 20.5 | 20.7 | 21.2 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 591.0 | 591.0 | 666.8 | 718.3 | 0 (0) | 0 (0) | 20.9 | 21.6 | 22.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 665.6 | 665.6 | 702.2 | 733.8 | 0 (0) | 0 (0) | 20.9 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 589.8 | 589.8 | 665.0 | 716.7 | 0 (0) | 0 (0) | 21.7 | 22.4 | 22.9 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 664.0 | 664.0 | 700.7 | 732.2 | 0 (0) | 0 (0) | 21.7 | 21.9 | 22.4 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 675.2 | 675.2 | 762.3 | 821.6 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | 749.2 | 749.2 | 814.5 | 850.6 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 673.2 | 673.2 | 763.9 | 823.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | 749.8 | 749.8 | 815.9 | 852.2 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | 907.2 | 907.2 | 1014.6 | 1076.5 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | 981.7 | 981.7 | 1068.6 | 1106.8 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | 908.1 | 908.1 | 1016.1 | 1078.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | 982.8 | 982.8 | 1070.2 | 1108.3 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 792.8 | 792.8 | 1000.7 | 1067.7 | 0 (0) | 0 (0) | 77.2 | 81.8 | 86.3 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 960.5 | 960.5 | 1019.8 | 1082.5 | 0 (0) | 0 (0) | 78.6 | 81.9 | 85.2 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | 906.1 | 906.1 | 1013.5 | 1075.5 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | 980.7 | 980.7 | 1067.7 | 1105.9 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a / post_trigger

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 192.9 | 192.9 | 197.9 | 232.9 | 0 (0) | 0 (0) | 80.2 | 81.3 | 83.4 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 221.8 | 221.8 | 227.5 | 285.9 | 0 (0) | 0 (0) | 80.7 | 81.4 | 84.0 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 194.1 | 194.1 | 198.5 | 233.0 | 0 (0) | 0 (0) | 82.6 | 83.8 | 85.8 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 222.0 | 222.0 | 229.1 | 287.9 | 0 (0) | 0 (0) | 83.0 | 83.8 | 86.5 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 194.0 | 194.0 | 198.7 | 231.2 | 0 (0) | 0 (0) | 82.3 | 83.4 | 85.5 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 221.8 | 221.8 | 228.1 | 284.8 | 0 (0) | 0 (0) | 82.7 | 83.5 | 86.2 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 195.4 | 195.4 | 198.5 | 233.4 | 0 (0) | 0 (0) | 81.1 | 82.3 | 84.3 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 223.6 | 223.6 | 227.3 | 288.0 | 0 (0) | 0 (0) | 81.6 | 82.4 | 85.0 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 178.6 | 178.6 | 196.4 | 251.8 | 0 (0) | 0 (0) | 80.2 | 81.3 | 83.4 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 275.3 | 275.3 | 297.6 | 349.6 | 0 (0) | 0 (0) | 80.7 | 81.4 | 84.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 179.7 | 179.7 | 197.0 | 253.1 | 0 (0) | 0 (0) | 80.8 | 81.9 | 84.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 273.4 | 273.4 | 297.6 | 349.9 | 0 (0) | 0 (0) | 81.2 | 82.0 | 84.6 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 179.9 | 179.9 | 196.8 | 253.4 | 0 (0) | 0 (0) | 80.8 | 81.9 | 84.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 272.9 | 272.9 | 296.9 | 349.1 | 0 (0) | 0 (0) | 81.2 | 82.0 | 84.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 180.2 | 180.2 | 196.7 | 252.9 | 0 (0) | 0 (0) | 81.2 | 82.4 | 84.4 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 272.6 | 272.6 | 296.4 | 348.3 | 0 (0) | 0 (0) | 81.7 | 82.5 | 85.1 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 194.0 | 194.0 | 205.4 | 260.1 | 0 (0) | 0 (0) | 123.1 | 123.2 | 123.3 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 301.6 | 301.6 | 319.8 | 365.4 | 0 (0) | 0 (0) | 123.1 | 123.2 | 123.3 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 194.8 | 194.8 | 203.7 | 259.4 | 0 (0) | 0 (0) | 122.5 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 301.8 | 301.8 | 320.7 | 365.6 | 0 (0) | 0 (0) | 122.6 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 195.3 | 195.3 | 203.7 | 259.2 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.6 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 301.6 | 301.6 | 320.6 | 365.6 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.7 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 195.9 | 195.9 | 203.7 | 259.2 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.6 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 301.6 | 301.6 | 320.6 | 365.6 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 332.0 | 332.0 | 334.1 | 349.8 | 0 (0) | 0 (0) | 97.1 | 97.2 | 97.6 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 332.1 | 332.1 | 333.1 | 341.8 | 0 (0) | 0 (0) | 97.1 | 97.2 | 97.6 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 332.1 | 332.1 | 334.0 | 349.9 | 0 (0) | 0 (0) | 97.5 | 97.7 | 98.0 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 331.9 | 331.9 | 333.0 | 341.8 | 0 (0) | 0 (0) | 97.6 | 97.7 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 332.1 | 332.1 | 334.0 | 350.0 | 0 (0) | 0 (0) | 98.4 | 98.6 | 98.9 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 331.8 | 331.8 | 332.9 | 341.8 | 0 (0) | 0 (0) | 98.4 | 98.5 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 324.5 | 324.5 | 329.4 | 349.1 | 0 (0) | 0 (0) | 20.4 | 20.6 | 20.9 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 325.6 | 325.6 | 327.5 | 342.6 | 0 (0) | 0 (0) | 20.7 | 20.8 | 21.1 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 324.4 | 324.4 | 329.3 | 349.0 | 0 (0) | 0 (0) | 20.9 | 21.0 | 21.3 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 325.4 | 325.4 | 327.3 | 342.6 | 0 (0) | 0 (0) | 21.1 | 21.2 | 21.5 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 324.5 | 324.5 | 329.2 | 349.0 | 0 (0) | 0 (0) | 21.6 | 21.8 | 22.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 325.3 | 325.3 | 327.2 | 342.6 | 0 (0) | 0 (0) | 21.9 | 22.0 | 22.3 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 65.5 | 65.5 | 71.2 | 132.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -36.4 | -36.4 | -35.0 | -25.2 | 37 (1) | 40 (1) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 66.4 | 66.4 | 71.3 | 132.6 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -36.4 | -36.4 | -35.1 | -25.3 | 37 (1) | 40 (1) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -20.9 | -19.8 | -11.9 | 48.0 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -38.5 | -38.5 | -35.3 | -28.6 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -20.8 | -19.6 | -11.7 | 47.4 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -38.5 | -38.5 | -35.3 | -28.3 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 176.5 | 176.5 | 178.0 | 178.5 | 0 (0) | 0 (0) | 77.2 | 78.5 | 80.8 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 164.3 | 164.3 | 178.9 | 180.7 | 0 (0) | 0 (0) | 77.7 | 78.6 | 81.5 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -20.6 | -19.4 | -11.4 | 48.5 | 6 (2) | 10 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -38.0 | -38.0 | -34.8 | -28.3 | 136 (4) | 146 (4) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a / strike episodes (all_real; terrain dense <= 0, legs <= 3 mm)

- E1|hwfront|t0|p60 terrain: 1 / 100 episodes (37 steps, info); worst: s2_env51 first 34.46 s (trigger k 1610), protrusion 36.37 mm
- E1|hwfront|t0|p70 terrain: 1 / 100 episodes (37 steps, info); worst: s2_env51 first 34.46 s (trigger k 1610), protrusion 36.41 mm
- E2|hwrear|t0|p60 terrain: 2 / 100 episodes (6 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.93 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 12.38 mm
- E2|hwfront|t0|p60 terrain: 4 / 100 episodes (136 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 38.5 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 28.3 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.74 mm
- E2|hwrear|t0|p70 terrain: 2 / 100 episodes (6 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.77 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 13.09 mm
- E2|hwfront|t0|p70 terrain: 4 / 100 episodes (136 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 38.54 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 28.26 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.22 mm
- C0e|hwrear|t0|p55 terrain: 2 / 100 episodes (6 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.61 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 12.12 mm
- C0e|hwfront|t0|p55 terrain: 4 / 100 episodes (136 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 37.96 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 27.79 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.44 mm

