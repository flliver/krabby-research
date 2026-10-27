# Floor-strike probe (PLAN step 9) -- shared results `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/results`

## Definitions (read these first)

- **TERRAIN clearance is VERTICAL only** ('directly below'): for a point of the camera envelope, its z minus the z of the terrain surface straight below it (a world-down cast on the run's terrain mesh; inside the stand-net table's footprint, the higher of that and the table top). A surface that is not under a point does not count: a camera moving sideways into a wall, a block face or the table side (a horizontal approach) is NOT measured.
- **corner** = the Isaac recorder's value: the min over the envelope's convex-hull corners. Exact for the lowest point, but blind to a terrain edge under the envelope between corners. **dense** = the min over every sampled envelope point (floor_dense.py), cast for every pair whose rigorous lower bound is below 60 mm, every table-row pair whose footprint crosses the table edge, and every part-b pair; pairs not cast are guaranteed >= 60 mm (their corner value is shown, an upper bound). **All strike / near counts use the dense value.**
- **Negative terrain values are protrusion depth**: the camera has no collider, so the envelope passes into the surface instead of being stopped. A strike is a value <= 0 mm. A body resting on a strike counts every step, so step counts are information only; the verdict is per EPISODE / CELL (first-strike time, max protrusion).
- **relief** = max - min of the terrain z under the dense points (the terrain range inside the envelope footprint). Part b flags a cell (`*`) when the relief at its min-clearance state is >= the margin being judged = |min dense clearance| (the cell's distance from the 0-mm strike line: the protrusion depth of a strike, the clearance of a pass). A flagged verdict could flip on flat ground (a strike may be a bump's, a pass may owe its margin to a dip): it is the terrain's as much as the pose's. The drop tiles are not flat (`floor_range_m` per cell in floor_b.json = the terrain range under the whole robot at the start).
- **Leg contact = <= 3 mm UNSIGNED** distance from the sampled envelope points to the leg-link meshes (an intersecting leg reads ~0-2.8 mm, never < 0). Leg values >= the cut (150 mm) are censored (`>=`).
- **Sampling caveat (as probe_cpu clearance_dense)**: the envelope is SAMPLED, not solid -- the box surface on a <= 4 mm grid; the 10 mm bracket modelled as the box's surface samples projected onto the mount plane at 0 and 5 mm (two layers; the bracket's real shape is not specified); S4's 80 mm post as a 20 x 20 mm column (a GUESS). A feature between samples can be missed by up to about the grid spacing x the local slope (<= ~4 mm); leg distances carry the 2.8 mm half-diagonal. The corners are exact hull vertices (the lowest point is exact).
- n<10 = below 10 mm. (eps) = episodes / cells with at least one such step.

## Provenance

| file | part | run | reader |
|---|---|---|---|
| floor_a_pooled.json | a_pooled | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z;/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2` | 57224323809928ea |
| floor_a_s1.json | a | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z` | 603c5cc951c22c9d |
| floor_a_s2.json | a | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2` | f72b98c9a1951552 |
| floor_b.json | b | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z` | 603c5cc951c22c9d |
| floor_c_s1.json | c_s1 | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T094752Z_c` | 57224323809928ea |
| floor_c_s2.json | c_s2 | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T094752Z_c` | 57224323809928ea |
| floor_checks__full_20261027T081458Z.json | checks | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z` | 603c5cc951c22c9d |
| floor_checks__full_20261027T081458Z_a2.json | checks | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2` | f72b98c9a1951552 |
| floor_checks__full_20261027T094752Z_c.json | checks | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T094752Z_c` | 57224323809928ea |
| summary__full_20261027T081458Z.md | summary | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z` | 603c5cc951c22c9d |
| summary__full_20261027T081458Z_a2.md | summary | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2` | f72b98c9a1951552 |
| summary__full_20261027T094752Z_c.md | summary | `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T094752Z_c` | 57224323809928ea |

## Checks

- dense-recheck self-test (floor_dense.py --selftest; synthetic block edge under a tilted envelope, 17577 corner-clear cases found): first: S2|hwright|t10|p50 corner 14.329 mm -> dense -5.0 mm (selected True); largest_corner_clearance: S4|hwleft|t0|p40 corner 57.032 mm -> dense -5.0 mm (selected True); table_edge: S2|hwright|t10|p50 corner 14.329 mm -> dense -5.0 mm (selected True) -- PASS
- [full_20261027T081458Z] part a: FK vs body_pos_w max 0.0152 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0029 / 0.0024 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.038 mm
  - part a dense terrain: 2116 / 16852560 pairs cast (1.03e+06 rays, 0.1 s; c_min<screen 959, bound-only 1157, table-edge-only 0); dense <= corner PASS (max excess 0.0018 mm; ? excess pairs, ? of them float ties on the table edge, kept at the corner value); corner -> dense max correction 18.88 mm, 427 pairs > 1 mm, 4 > 10 mm; steps <= 0 corner 234 -> dense 241, < 10 mm 338 -> 343; every pair not cast >= 60.01 mm (bound)
- [full_20261027T081458Z] part b: FK vs body_pos_w max 0.0155 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0033 / 0.0033 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.873 mm
  - part b dense terrain: 1630800 / 1630800 pairs cast (8.78e+08 rays, 9.1 s; c_min<screen 109842, bound-only 2911, table-edge-only 0, all pairs); dense <= corner PASS (max excess 0.0053 mm; ? excess pairs, ? of them float ties on the table edge, kept at the corner value); corner -> dense max correction 15.57 mm, 98664 pairs > 1 mm, 50 > 10 mm; steps <= 0 corner 89347 -> dense 89493, < 10 mm 100381 -> 100486; every pair cast
- [full_20261027T081458Z_a2] part a: FK vs body_pos_w max 0.0148 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0033 / 0.0033 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.038 mm
  - part a dense terrain: 2024 / 16735872 pairs cast (9.84e+05 rays, 0.1 s; c_min<screen 1152, bound-only 872, table-edge-only 0); dense <= corner PASS (max excess 0.001 mm; ? excess pairs, ? of them float ties on the table edge, kept at the corner value); corner -> dense max correction 3.81 mm, 177 pairs > 1 mm, 0 > 10 mm; steps <= 0 corner 500 -> dense 500, < 10 mm 548 -> 548; every pair not cast >= 60.16 mm (bound)
- [full_20261027T094752Z_c] part c_s1: FK vs body_pos_w max 0.0149 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0029 / 0.0029 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.03 mm
  - part c_s1 dense terrain: 2286834 / 57600000 pairs cast (1.31e+09 rays, 19.0 s; c_min<screen 635003, bound-only 55795, table-edge-only 1596036); dense <= corner PASS (max excess 662.4991 mm; 29 excess pairs, 29 of them float ties on the table edge, kept at the corner value); corner -> dense max correction 660.97 mm, 102804 pairs > 1 mm, 345 > 10 mm; steps <= 0 corner 89304 -> dense 89379, < 10 mm 98897 -> 98968; every pair not cast >= 60.0 mm (bound)
- [full_20261027T094752Z_c] part c_s2: FK vs body_pos_w max 0.0148 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0019 / 0.0019 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.024 mm
  - part c_s2 dense terrain: 2355540 / 57600000 pairs cast (1.34e+09 rays, 19.4 s; c_min<screen 645062, bound-only 49057, table-edge-only 1661421); dense <= corner PASS (max excess 679.3231 mm; 31 excess pairs, 31 of them float ties on the table edge, kept at the corner value); corner -> dense max correction 679.32 mm, 100244 pairs > 1 mm, 743 > 10 mm; steps <= 0 corner 94765 -> dense 94998, < 10 mm 106591 -> 106689; every pair not cast >= 60.0 mm (bound)

## Part a (pooled) (200 episodes, 699759 states)

- seed 1 (`/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z`): 100 episodes; crab_failure triggers held 250 steps: 18 ended, 2 open at close; replay vs recorded: {"recorded": "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed001/2026-10-23_16-23-09", "steps_compared": 338911, "max_abs_root_pos_m": 1.3674125671386719, "max_abs_joint_pos_rad": 8.81345272064209, "bitwise": false, "envs_diverging": 99, "earliest_divergence_k": 1355}
- seed 2 (`/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T081458Z_a2`): 100 episodes; crab_failure triggers held 250 steps: 19 ended, 1 open at close; replay vs recorded: {"recorded": "/home/nickmagus/krabby/krabby-research/parkour/outputs/omni_plan/task4/F19/lr/T4F19_sel_tstar/field_hard__omni/seed002/2026-10-23_16-26-55", "steps_compared": 337089, "max_abs_root_pos_m": 1.1080741882324219, "max_abs_joint_pos_rad": 4.051865100860596, "bitwise": false, "envs_diverging": 99, "earliest_divergence_k": 1206}

### a (pooled) / all_real

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 159.6 | 159.6 | 293.0 | 927.8 | 0 (0) | 0 (0) | 80.2 | 84.1 | 88.0 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 220.8 | 220.8 | 293.9 | 950.8 | 0 (0) | 0 (0) | 80.7 | 84.2 | 86.8 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 161.2 | 161.2 | 295.0 | 930.6 | 0 (0) | 0 (0) | 82.6 | 86.5 | 90.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 219.9 | 219.9 | 295.6 | 953.9 | 0 (0) | 0 (0) | 83.0 | 86.7 | 89.3 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 161.2 | 161.2 | 291.9 | 928.1 | 0 (0) | 0 (0) | 82.3 | 86.3 | 90.3 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 219.1 | 219.1 | 293.1 | 951.2 | 0 (0) | 0 (0) | 82.7 | 86.4 | 89.1 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 162.4 | 162.4 | 294.8 | 929.9 | 0 (0) | 0 (0) | 81.1 | 85.0 | 89.0 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 220.9 | 220.9 | 295.7 | 953.0 | 0 (0) | 0 (0) | 81.6 | 85.2 | 87.8 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 160.7 | 160.7 | 417.7 | 801.3 | 0 (0) | 0 (0) | 80.2 | 84.1 | 88.0 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 232.2 | 232.2 | 420.9 | 827.0 | 0 (0) | 0 (0) | 80.7 | 84.2 | 86.8 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 162.3 | 162.3 | 417.6 | 802.1 | 0 (0) | 0 (0) | 80.8 | 84.7 | 88.7 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 233.4 | 233.4 | 421.2 | 827.8 | 0 (0) | 0 (0) | 81.2 | 84.8 | 87.5 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 161.9 | 161.9 | 416.1 | 800.9 | 0 (0) | 0 (0) | 80.8 | 84.7 | 88.8 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 233.5 | 233.5 | 420.1 | 826.2 | 0 (0) | 0 (0) | 81.2 | 84.9 | 87.5 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 162.0 | 162.0 | 414.9 | 799.9 | 0 (0) | 0 (0) | 81.2 | 85.1 | 89.1 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 233.7 | 233.7 | 419.4 | 825.1 | 0 (0) | 0 (0) | 81.7 | 85.3 | 87.9 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 193.5 | 193.5 | 458.6 | 764.0 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.6 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 256.8 | 256.8 | 463.3 | 780.8 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.5 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 194.5 | 194.5 | 457.9 | 762.0 | 0 (0) | 0 (0) | 122.5 | 122.9 | 123.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 255.7 | 255.7 | 463.5 | 778.4 | 0 (0) | 0 (0) | 122.6 | 122.9 | 123.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 194.3 | 194.3 | 458.0 | 764.2 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 255.6 | 255.6 | 463.4 | 780.6 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 194.3 | 194.3 | 458.0 | 767.0 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 255.6 | 255.6 | 463.4 | 783.3 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 332.0 | 332.0 | 460.1 | 783.0 | 0 (0) | 0 (0) | 97.1 | 97.6 | 98.2 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 332.1 | 332.1 | 461.1 | 794.8 | 0 (0) | 0 (0) | 97.1 | 97.1 | 97.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 332.1 | 332.1 | 460.1 | 780.9 | 0 (0) | 0 (0) | 97.5 | 98.1 | 98.7 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 331.9 | 331.9 | 461.1 | 792.7 | 0 (0) | 0 (0) | 97.5 | 97.6 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 332.1 | 332.1 | 460.1 | 779.3 | 0 (0) | 0 (0) | 98.4 | 99.0 | 99.5 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 331.8 | 331.8 | 461.2 | 791.2 | 0 (0) | 0 (0) | 98.4 | 98.4 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 324.5 | 324.5 | 457.8 | 700.8 | 0 (0) | 0 (0) | 20.4 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 325.6 | 325.6 | 466.6 | 718.4 | 0 (0) | 0 (0) | 20.5 | 20.7 | 21.2 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 324.4 | 324.4 | 457.8 | 698.6 | 0 (0) | 0 (0) | 20.9 | 21.5 | 22.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 325.4 | 325.4 | 466.6 | 716.1 | 0 (0) | 0 (0) | 20.9 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 324.5 | 324.5 | 457.8 | 697.0 | 0 (0) | 0 (0) | 21.6 | 22.3 | 22.8 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 325.3 | 325.3 | 466.6 | 714.6 | 0 (0) | 0 (0) | 21.7 | 21.9 | 22.4 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 65.5 | 65.5 | 408.4 | 792.1 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -36.4 | -36.4 | 330.7 | 835.2 | 72 (2) | 79 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 66.4 | 66.4 | 409.4 | 793.4 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -36.4 | -36.4 | 332.0 | 836.5 | 72 (2) | 79 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -20.9 | -19.8 | 153.7 | 1041.0 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -38.5 | -38.5 | 81.5 | 1089.2 | 191 (5) | 230 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -20.8 | -19.6 | 154.5 | 1042.2 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -38.5 | -38.5 | 82.8 | 1090.6 | 191 (5) | 231 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 138.2 | 138.2 | 188.6 | 1029.4 | 0 (0) | 0 (0) | 77.2 | 81.6 | 86.1 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 164.3 | 164.3 | 187.3 | 1050.9 | 0 (0) | 0 (0) | 77.7 | 81.8 | 84.7 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -20.6 | -19.4 | 153.9 | 1040.2 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -38.0 | -38.0 | 82.6 | 1088.3 | 191 (5) | 230 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a (pooled) / walk

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 603.8 | 603.8 | 869.3 | 964.5 | 0 (0) | 0 (0) | 80.2 | 84.2 | 88.2 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 863.0 | 863.0 | 916.1 | 974.9 | 0 (0) | 0 (0) | 81.3 | 84.3 | 87.0 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 607.2 | 607.2 | 871.2 | 967.2 | 0 (0) | 0 (0) | 82.6 | 86.6 | 90.8 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 865.8 | 865.8 | 919.1 | 977.4 | 0 (0) | 0 (0) | 83.7 | 86.8 | 89.5 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 610.5 | 610.5 | 868.2 | 964.4 | 0 (0) | 0 (0) | 82.3 | 86.3 | 90.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 866.9 | 866.9 | 916.5 | 974.8 | 0 (0) | 0 (0) | 83.4 | 86.5 | 89.3 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 604.3 | 604.3 | 870.6 | 966.4 | 0 (0) | 0 (0) | 81.1 | 85.1 | 89.3 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 863.5 | 863.5 | 918.2 | 976.9 | 0 (0) | 0 (0) | 82.2 | 85.3 | 88.0 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 498.8 | 498.8 | 741.9 | 836.7 | 0 (0) | 0 (0) | 80.2 | 84.2 | 88.2 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 738.0 | 738.0 | 794.2 | 848.2 | 0 (0) | 0 (0) | 81.3 | 84.3 | 87.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 500.4 | 500.4 | 741.7 | 837.3 | 0 (0) | 0 (0) | 80.8 | 84.8 | 88.9 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 740.3 | 740.3 | 795.0 | 848.8 | 0 (0) | 0 (0) | 81.8 | 84.9 | 87.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 500.7 | 500.7 | 740.3 | 835.9 | 0 (0) | 0 (0) | 80.8 | 84.8 | 89.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 738.9 | 738.9 | 793.7 | 847.4 | 0 (0) | 0 (0) | 81.9 | 84.9 | 87.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 499.3 | 499.3 | 739.4 | 834.7 | 0 (0) | 0 (0) | 81.2 | 85.2 | 89.3 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 737.2 | 737.2 | 792.6 | 846.4 | 0 (0) | 0 (0) | 82.3 | 85.3 | 88.1 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 487.3 | 487.3 | 701.4 | 791.7 | 0 (0) | 0 (0) | 123.1 | 123.3 | 123.6 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 704.3 | 704.3 | 751.1 | 800.5 | 0 (0) | 0 (0) | 123.2 | 123.3 | 123.5 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 488.2 | 488.2 | 699.1 | 789.6 | 0 (0) | 0 (0) | 122.5 | 122.9 | 123.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 702.5 | 702.5 | 748.6 | 798.4 | 0 (0) | 0 (0) | 122.7 | 122.9 | 123.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 487.1 | 487.1 | 700.9 | 791.8 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 704.9 | 704.9 | 750.6 | 800.4 | 0 (0) | 0 (0) | 122.4 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 486.4 | 486.4 | 703.4 | 794.5 | 0 (0) | 0 (0) | 122.3 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 707.9 | 707.9 | 753.1 | 803.1 | 0 (0) | 0 (0) | 122.4 | 122.7 | 122.8 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 600.5 | 600.5 | 730.7 | 801.0 | 0 (0) | 0 (0) | 97.1 | 97.6 | 98.2 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 721.0 | 721.0 | 774.9 | 810.2 | 0 (0) | 0 (0) | 97.1 | 97.1 | 97.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 598.5 | 598.5 | 728.4 | 798.9 | 0 (0) | 0 (0) | 97.5 | 98.1 | 98.7 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 718.2 | 718.2 | 772.7 | 808.1 | 0 (0) | 0 (0) | 97.5 | 97.6 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 597.1 | 597.1 | 727.1 | 797.3 | 0 (0) | 0 (0) | 98.4 | 99.0 | 99.6 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 716.0 | 716.0 | 771.1 | 806.6 | 0 (0) | 0 (0) | 98.4 | 98.4 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 520.6 | 520.6 | 651.7 | 720.6 | 0 (0) | 0 (0) | 20.5 | 21.1 | 21.7 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 665.8 | 665.8 | 699.6 | 733.2 | 0 (0) | 0 (0) | 20.5 | 20.7 | 21.2 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 518.6 | 518.6 | 649.5 | 718.4 | 0 (0) | 0 (0) | 20.9 | 21.6 | 22.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 663.5 | 663.5 | 697.3 | 731.0 | 0 (0) | 0 (0) | 20.9 | 21.1 | 21.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 517.1 | 517.1 | 648.0 | 716.8 | 0 (0) | 0 (0) | 21.7 | 22.3 | 22.9 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 661.9 | 661.9 | 695.6 | 729.4 | 0 (0) | 0 (0) | 21.7 | 21.9 | 22.4 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 624.2 | 624.2 | 760.4 | 816.2 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | 749.2 | 749.2 | 812.2 | 852.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 625.8 | 625.8 | 762.0 | 817.6 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | 749.8 | 749.8 | 813.6 | 853.4 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | 852.5 | 852.5 | 1013.7 | 1070.5 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | 981.7 | 981.7 | 1066.1 | 1108.0 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | 850.5 | 850.5 | 1015.1 | 1071.9 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | 982.8 | 982.8 | 1067.6 | 1109.5 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 686.5 | 686.5 | 970.1 | 1066.5 | 0 (0) | 0 (0) | 77.2 | 81.7 | 86.3 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 960.5 | 960.5 | 1015.7 | 1076.7 | 0 (0) | 0 (0) | 78.4 | 81.8 | 84.9 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | 852.6 | 852.6 | 1012.7 | 1069.6 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | 980.7 | 980.7 | 1065.2 | 1107.1 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a (pooled) / post_trigger

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 159.6 | 159.6 | 185.2 | 234.7 | 0 (0) | 0 (0) | 80.2 | 81.5 | 84.4 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 220.8 | 220.8 | 229.0 | 279.2 | 0 (0) | 0 (0) | 80.7 | 81.5 | 84.1 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 161.2 | 161.2 | 193.2 | 239.2 | 0 (0) | 0 (0) | 82.6 | 84.0 | 86.8 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 219.9 | 219.9 | 229.8 | 281.1 | 0 (0) | 0 (0) | 83.0 | 83.9 | 86.5 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 161.2 | 161.2 | 193.1 | 238.8 | 0 (0) | 0 (0) | 82.3 | 83.7 | 86.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 219.1 | 219.1 | 229.0 | 278.5 | 0 (0) | 0 (0) | 82.7 | 83.6 | 86.3 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 162.4 | 162.4 | 189.2 | 238.2 | 0 (0) | 0 (0) | 81.1 | 82.5 | 85.3 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 220.9 | 220.9 | 228.8 | 280.8 | 0 (0) | 0 (0) | 81.6 | 82.4 | 85.0 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 160.7 | 160.7 | 192.2 | 255.2 | 0 (0) | 0 (0) | 80.2 | 81.5 | 84.4 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 232.2 | 232.2 | 274.4 | 348.1 | 0 (0) | 0 (0) | 80.7 | 81.5 | 84.1 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 162.3 | 162.3 | 193.7 | 254.9 | 0 (0) | 0 (0) | 80.8 | 82.1 | 85.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 233.4 | 233.4 | 272.6 | 349.2 | 0 (0) | 0 (0) | 81.2 | 82.0 | 84.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 161.9 | 161.9 | 193.4 | 254.7 | 0 (0) | 0 (0) | 80.8 | 82.1 | 85.0 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 233.5 | 233.5 | 272.2 | 348.7 | 0 (0) | 0 (0) | 81.2 | 82.1 | 84.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 162.0 | 162.0 | 193.1 | 254.7 | 0 (0) | 0 (0) | 81.2 | 82.6 | 85.4 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 233.7 | 233.7 | 271.9 | 347.6 | 0 (0) | 0 (0) | 81.7 | 82.5 | 85.1 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 193.5 | 193.5 | 206.2 | 265.3 | 0 (0) | 0 (0) | 123.1 | 123.2 | 123.3 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 256.8 | 256.8 | 291.2 | 359.8 | 0 (0) | 0 (0) | 123.1 | 123.2 | 123.3 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 194.5 | 194.5 | 206.0 | 264.1 | 0 (0) | 0 (0) | 122.5 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 255.7 | 255.7 | 291.9 | 360.4 | 0 (0) | 0 (0) | 122.6 | 122.7 | 122.9 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 194.3 | 194.3 | 205.9 | 264.0 | 0 (0) | 0 (0) | 122.3 | 122.5 | 122.7 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 255.6 | 255.6 | 291.7 | 360.3 | 0 (0) | 0 (0) | 122.3 | 122.5 | 122.7 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 194.3 | 194.3 | 205.9 | 264.6 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.7 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 255.6 | 255.6 | 291.7 | 360.3 | 0 (0) | 0 (0) | 122.3 | 122.4 | 122.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 332.0 | 332.0 | 335.3 | 360.7 | 0 (0) | 0 (0) | 97.1 | 97.3 | 97.7 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 332.1 | 332.1 | 334.7 | 363.7 | 0 (0) | 0 (0) | 97.1 | 97.2 | 97.6 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 332.1 | 332.1 | 335.2 | 360.7 | 0 (0) | 0 (0) | 97.5 | 97.8 | 98.1 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 331.9 | 331.9 | 334.6 | 363.7 | 0 (0) | 0 (0) | 97.6 | 97.7 | 98.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 332.1 | 332.1 | 335.2 | 360.9 | 0 (0) | 0 (0) | 98.4 | 98.6 | 99.0 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 331.8 | 331.8 | 334.6 | 363.7 | 0 (0) | 0 (0) | 98.4 | 98.6 | 99.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 324.5 | 324.5 | 333.4 | 352.7 | 0 (0) | 0 (0) | 20.4 | 20.6 | 21.0 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | 325.6 | 325.6 | 330.4 | 369.7 | 0 (0) | 0 (0) | 20.7 | 20.8 | 21.0 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | 324.4 | 324.4 | 333.3 | 352.8 | 0 (0) | 0 (0) | 20.9 | 21.0 | 21.4 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | 325.4 | 325.4 | 330.2 | 370.0 | 0 (0) | 0 (0) | 21.1 | 21.2 | 21.4 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | 324.5 | 324.5 | 333.3 | 352.9 | 0 (0) | 0 (0) | 21.6 | 21.8 | 22.2 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | 325.3 | 325.3 | 330.1 | 370.2 | 0 (0) | 0 (0) | 21.9 | 22.0 | 22.2 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | 65.5 | 65.5 | 72.8 | 131.2 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -36.4 | -36.4 | -34.2 | -15.2 | 72 (2) | 79 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | 66.4 | 66.4 | 73.1 | 131.2 | 0 (0) | 0 (0) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -36.4 | -36.4 | -34.3 | -14.5 | 72 (2) | 79 (2) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -20.9 | -19.8 | -9.0 | 48.1 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -38.5 | -38.5 | -34.7 | -23.3 | 191 (5) | 230 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -20.8 | -19.6 | -8.5 | 47.9 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -38.5 | -38.5 | -34.8 | -22.6 | 191 (5) | 231 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 138.2 | 138.2 | 171.8 | 173.5 | 0 (0) | 0 (0) | 77.2 | 78.7 | 81.9 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 164.3 | 164.3 | 172.1 | 176.6 | 0 (0) | 0 (0) | 77.7 | 78.7 | 81.6 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -20.6 | -19.4 | -8.7 | 48.6 | 8 (3) | 14 (3) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -38.0 | -38.0 | -34.2 | -23.2 | 191 (5) | 230 (6) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### a (pooled) / strike episodes (all_real; terrain dense <= 0, legs <= 3 mm)

- E1|hwfront|t0|p60 terrain: 2 / 200 episodes (72 steps, info); worst: s2_env51 first 34.46 s (trigger k 1610), protrusion 36.37 mm; s1_env91 first 42.72 s (trigger k 2090), protrusion 29.58 mm
- E1|hwfront|t0|p70 terrain: 2 / 200 episodes (72 steps, info); worst: s2_env51 first 34.46 s (trigger k 1610), protrusion 36.41 mm; s1_env91 first 42.72 s (trigger k 2090), protrusion 28.99 mm
- E2|hwrear|t0|p60 terrain: 3 / 200 episodes (8 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.93 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 12.38 mm; s1_env74 first 33.2 s (trigger k 1618), protrusion 8.78 mm
- E2|hwfront|t0|p60 terrain: 5 / 200 episodes (191 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 38.5 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 28.3 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.74 mm
- E2|hwrear|t0|p70 terrain: 3 / 200 episodes (8 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.77 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 13.09 mm; s1_env74 first 33.2 s (trigger k 1618), protrusion 8.22 mm
- E2|hwfront|t0|p70 terrain: 5 / 200 episodes (191 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 38.54 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 28.26 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.22 mm
- C0e|hwrear|t0|p55 terrain: 3 / 200 episodes (8 steps, info); worst: s2_env46 first 29.56 s (trigger k 1440), protrusion 20.61 mm; s2_env28 first 28.84 s (trigger k 1408), protrusion 12.12 mm; s1_env74 first 33.2 s (trigger k 1618), protrusion 8.49 mm
- C0e|hwfront|t0|p55 terrain: 5 / 200 episodes (191 steps, info); worst: s2_env51 first 34.26 s (trigger k 1610), protrusion 37.96 mm; s2_env28 first 29.7 s (trigger k 1408), protrusion 27.79 mm; s2_env41 first 41.76 s (trigger k 2039), protrusion 21.44 mm


## Part b (225 episodes, 33975 states)

max |applied torque| over the run: 0.0 (drives off -> 0)

### b / all

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 162.8 | 162.8 | 173.7 | 189.0 | 0 (0) | 0 (0) | 80.1 | 80.2 | 80.2 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 168.5 | 168.7 | 176.7 | 186.6 | 0 (0) | 0 (0) | 79.7 | 80.2 | 80.2 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 163.1 | 163.1 | 174.2 | 190.5 | 0 (0) | 0 (0) | 82.5 | 82.6 | 82.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 168.1 | 169.1 | 178.2 | 188.7 | 0 (0) | 0 (0) | 82.0 | 82.6 | 82.6 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 162.8 | 162.8 | 174.1 | 190.3 | 0 (0) | 0 (0) | 82.2 | 82.3 | 82.3 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 167.8 | 167.8 | 178.4 | 188.8 | 0 (0) | 0 (0) | 81.7 | 82.3 | 82.3 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 163.4 | 163.4 | 174.2 | 190.1 | 0 (0) | 0 (0) | 81.1 | 81.1 | 81.1 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 168.0 | 168.0 | 177.5 | 187.8 | 0 (0) | 0 (0) | 80.6 | 81.1 | 81.1 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 162.6 | 162.6 | 175.8 | 185.6 | 0 (0) | 0 (0) | 80.1 | 80.2 | 80.2 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 152.3 | 152.9 | 176.0 | 186.2 | 0 (0) | 0 (0) | 79.7 | 80.2 | 80.2 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 164.6 | 164.9 | 176.7 | 186.4 | 0 (0) | 0 (0) | 80.7 | 80.8 | 80.8 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 151.9 | 151.9 | 175.6 | 187.8 | 0 (0) | 0 (0) | 80.2 | 80.8 | 80.8 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 164.6 | 164.8 | 176.7 | 186.5 | 0 (0) | 0 (0) | 80.7 | 80.8 | 80.8 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 152.1 | 152.1 | 175.8 | 187.6 | 0 (0) | 0 (0) | 80.2 | 80.8 | 80.8 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 164.7 | 164.7 | 176.7 | 186.7 | 0 (0) | 0 (0) | 81.1 | 81.2 | 81.2 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 152.2 | 152.2 | 176.2 | 187.5 | 0 (0) | 0 (0) | 80.7 | 81.2 | 81.2 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | 165.8 | 165.8 | 175.5 | 184.3 | 0 (0) | 0 (0) | 30.0 | 63.4 | 123.1 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | 168.4 | 168.6 | 179.9 | 189.8 | 0 (0) | 0 (0) | 29.2 | 65.3 | 123.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | 165.3 | 165.3 | 176.4 | 184.9 | 0 (0) | 0 (0) | 31.4 | 64.8 | 122.5 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | 169.9 | 170.0 | 180.4 | 190.5 | 0 (0) | 0 (0) | 30.2 | 67.3 | 122.5 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | 165.8 | 165.8 | 176.4 | 184.8 | 0 (0) | 0 (0) | 30.9 | 65.6 | 122.3 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | 169.7 | 169.7 | 180.9 | 190.5 | 0 (0) | 0 (0) | 29.6 | 67.4 | 122.3 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | 166.4 | 166.4 | 176.9 | 185.3 | 0 (0) | 0 (0) | 31.2 | 66.0 | 122.3 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | 169.6 | 169.6 | 181.2 | 190.6 | 0 (0) | 0 (0) | 29.8 | 67.9 | 122.3 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | 199.4 | 199.4 | 199.5 | 258.1 | 0 (0) | 0 (0) | 20.9 | 31.2 | 97.1 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | 185.8 | 185.8 | 185.8 | 268.1 | 0 (0) | 0 (0) | 20.2 | 37.3 | 97.1 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | 196.9 | 196.9 | 197.0 | 255.7 | 0 (0) | 0 (0) | 19.8 | 30.4 | 97.5 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | 183.6 | 183.6 | 183.6 | 265.2 | 0 (0) | 0 (0) | 19.2 | 36.1 | 97.5 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | 195.1 | 195.1 | 195.1 | 253.7 | 0 (0) | 0 (0) | 19.5 | 30.1 | 98.4 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | 182.0 | 182.0 | 182.0 | 262.9 | 0 (0) | 0 (0) | 18.9 | 35.5 | 98.4 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | 112.0 | 113.3 | 112.0 | 165.5 | 0 (0) | 0 (0) | 0.0 | 0.1 | 19.7 | 95 (11) | 124 (12) |
| S4|hwleft|t0|p60 | 105.1 | 105.1 | 116.9 | 175.9 | 0 (0) | 0 (0) | 0.0 | 0.1 | 19.7 | 98 (10) | 138 (11) |
| S4|hwright|t0|p50 | 109.7 | 111.7 | 109.7 | 162.8 | 0 (0) | 0 (0) | 0.0 | 0.1 | 20.1 | 103 (11) | 128 (12) |
| S4|hwleft|t0|p50 | 103.1 | 103.1 | 114.8 | 174.3 | 0 (0) | 0 (0) | 0.0 | 0.1 | 20.1 | 111 (11) | 144 (12) |
| S4|hwright|t0|p40 | 107.6 | 110.9 | 107.7 | 160.7 | 0 (0) | 0 (0) | 0.0 | 0.1 | 20.9 | 107 (11) | 132 (12) |
| S4|hwleft|t0|p40 | 101.8 | 101.8 | 113.4 | 173.3 | 0 (0) | 0 (0) | 0.0 | 0.1 | 20.9 | 115 (11) | 148 (12) |
| E1|hwrear|t0|p60 | -35.1 | -33.6 | -34.8 | -32.3 | 8793 (93) | 9728 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -36.7 | -36.4 | -34.8 | -31.1 | 8831 (96) | 9800 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | -35.4 | -33.2 | -35.3 | -32.3 | 8792 (95) | 9733 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -36.9 | -36.5 | -35.0 | -31.2 | 8888 (95) | 9803 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -35.7 | -35.2 | -34.7 | -32.8 | 8836 (89) | 10207 (97) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -38.6 | -38.6 | -33.5 | -30.5 | 9286 (95) | 10279 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -35.7 | -35.4 | -34.7 | -33.2 | 8839 (89) | 10210 (97) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -38.8 | -38.8 | -33.8 | -30.6 | 9251 (96) | 10281 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 152.0 | 152.1 | 171.8 | 177.0 | 0 (0) | 0 (0) | 77.1 | 77.2 | 77.2 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 153.9 | 153.9 | 168.7 | 179.4 | 0 (0) | 0 (0) | 76.6 | 77.2 | 77.2 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -35.2 | -34.6 | -34.2 | -32.3 | 8795 (89) | 10183 (97) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -37.8 | -37.8 | -33.0 | -30.1 | 9182 (95) | 10262 (98) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### b / strikes per CELL (terrain dense <= 0; one env per cell)

| camera | cells with strike | of which relief-flagged | earliest first strike (s) | max protrusion (mm) | cells relief-flagged (all) | steps <= 0 (info) | cells with leg contact |
|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwleft|t20|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwright|t0|p80 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwleft|t0|p80 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwright|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwleft|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwright|t10|p80 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S0|hwleft|t10|p80 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwright|t20|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwleft|t20|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwright|t10|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwleft|t10|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwright|t10|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwleft|t10|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwright|t10|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S1|hwleft|t10|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwright|t20|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwleft|t20|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwright|t10|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwleft|t10|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwright|t10|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwleft|t10|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwright|t10|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S2|hwleft|t10|p70 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwright|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwleft|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwright|t0|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwleft|t0|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwright|t0|p40 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S3|hwleft|t0|p40 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| S4|hwright|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 11 |
| S4|hwleft|t0|p60 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 10 |
| S4|hwright|t0|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 11 |
| S4|hwleft|t0|p50 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 11 |
| S4|hwright|t0|p40 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 11 |
| S4|hwleft|t0|p40 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 11 |
| E1|hwrear|t0|p60 | 93 / 225 | 23 | 0.2 | 35.1 | 27 | 8793 | 0 |
| E1|hwfront|t0|p60 | 96 / 225 | 21 | 0.2 | 36.7 | 23 | 8831 | 0 |
| E1|hwrear|t0|p70 | 95 / 225 | 22 | 0.2 | 35.4 | 24 | 8792 | 0 |
| E1|hwfront|t0|p70 | 95 / 225 | 17 | 0.2 | 36.9 | 20 | 8888 | 0 |
| E2|hwrear|t0|p60 | 89 / 225 | 12 | 0.2 | 35.7 | 17 | 8836 | 0 |
| E2|hwfront|t0|p60 | 95 / 225 | 20 | 0.2 | 38.6 | 23 | 9286 | 0 |
| E2|hwrear|t0|p70 | 89 / 225 | 12 | 0.2 | 35.7 | 16 | 8839 | 0 |
| E2|hwfront|t0|p70 | 96 / 225 | 20 | 0.2 | 38.8 | 22 | 9251 | 0 |
| C0s|hwright|t0|p54 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| C0s|hwleft|t0|p54 | 0 / 225 | 0 | - | 0.0 | 0 | 0 | 0 |
| C0e|hwrear|t0|p55 | 89 / 225 | 14 | 0.2 | 35.2 | 19 | 8795 | 0 |
| C0e|hwfront|t0|p55 | 95 / 225 | 23 | 0.2 | 37.8 | 26 | 9182 | 0 |

### b / struck cells per camera (cell: first strike s, max protrusion mm, relief at min mm; * = relief >= |min clearance|, the margin judged)

- E1|hwrear|t0|p60: roll+15_pitch+90 0.16 s, 35.12 mm, relief 15.5; roll+85_pitch+30 0.94 s, 34.51 mm, relief 19.7; roll+30_pitch+75 0.32 s, 33.6 mm, relief 9.6; roll-85_pitch+85 0.24 s, 33.15 mm, relief 8.9; roll+45_pitch+85 0.22 s, 33.06 mm, relief 13.3; roll+75_pitch+75 0.6 s, 32.36 mm, relief 8.1; roll-30_pitch+90 0.16 s, 32.19 mm, relief 17.1; roll-75_pitch+30 0.96 s, 32.13 mm, relief 5.1 ...
- E1|hwfront|t0|p60: roll-15_pitch-60 0.38 s, 36.69 mm, relief 12.6; roll-15_pitch-75 0.28 s, 36.42 mm, relief 9.0; roll-15_pitch-45 0.46 s, 35.99 mm, relief 20.6; roll-85_pitch-75 0.38 s, 34.95 mm, relief 18.7; roll+15_pitch-90 0.16 s, 33.86 mm, relief 10.7; roll-45_pitch-30 0.86 s, 33.51 mm, relief 11.3; roll+60_pitch-30 0.82 s, 31.86 mm, relief 15.8; roll-15_pitch-85 0.2 s, 31.27 mm, relief 6.3 ...
- E1|hwrear|t0|p70: roll+15_pitch+90 0.16 s, 35.36 mm, relief 15.9; roll+85_pitch+30 0.94 s, 34.14 mm, relief 19.2; roll+30_pitch+75 0.32 s, 33.55 mm, relief 9.1; roll+45_pitch+85 0.22 s, 33.43 mm, relief 12.7; roll-85_pitch+85 0.24 s, 32.74 mm, relief 8.2; roll-30_pitch+90 0.16 s, 32.66 mm, relief 16.9; roll+75_pitch+75 0.6 s, 32.23 mm, relief 8.1; roll-75_pitch+30 0.96 s, 32.11 mm, relief 5.0 ...
- E1|hwfront|t0|p70: roll-15_pitch-60 0.38 s, 36.9 mm, relief 12.1; roll-15_pitch-75 0.28 s, 36.42 mm, relief 8.8; roll-15_pitch-45 0.46 s, 36.23 mm, relief 19.7; roll-85_pitch-75 0.38 s, 35.55 mm, relief 18.0; roll+15_pitch-90 0.16 s, 33.5 mm, relief 10.2; roll-45_pitch-30 0.88 s, 33.46 mm, relief 10.9; roll-15_pitch-85 0.2 s, 32.0 mm, relief 5.6; roll+60_pitch-30 0.82 s, 31.6 mm, relief 15.4 ...
- E2|hwrear|t0|p60: roll+30_pitch+45 0.48 s, 35.67 mm, relief 8.4; roll-45_pitch+30 0.62 s, 35.17 mm, relief 14.3; roll-45_pitch+60 0.42 s, 35.1 mm, relief 10.4; roll+75_pitch+60 0.5 s, 34.02 mm, relief 15.5; roll+75_pitch+15 1.72 s, 33.53 mm, relief 8.1; roll+60_pitch+75 0.36 s, 33.45 mm, relief 16.1; roll+60_pitch+90 0.16 s, 33.16 mm, relief 11.2; roll-75_pitch+60 0.62 s, 32.9 mm, relief 7.5 ...
- E2|hwfront|t0|p60: roll-85_pitch-90 0.16 s, 38.57 mm, relief 13.3; roll+45_pitch-15 1.32 s, 36.08 mm, relief 10.8; roll+85_pitch-75 0.4 s, 33.6 mm, relief 11.8; roll-90_pitch-60 0.52 s, 31.84 mm, relief 10.2; roll-75_pitch-85 0.24 s, 31.49 mm, relief 3.7; roll-90_pitch-85 0.24 s, 30.98 mm, relief 6.3; roll+85_pitch-60 0.5 s, 30.96 mm, relief 19.8; roll+0_pitch-60 0.42 s, 30.71 mm, relief 11.0 ...
- E2|hwrear|t0|p70: roll+30_pitch+45 0.48 s, 35.72 mm, relief 7.5; roll-45_pitch+30 0.62 s, 35.35 mm, relief 14.2; roll-45_pitch+60 0.42 s, 35.11 mm, relief 10.2; roll+75_pitch+15 1.72 s, 33.83 mm, relief 7.8; roll+75_pitch+60 0.5 s, 33.53 mm, relief 15.7; roll+60_pitch+90 0.16 s, 33.44 mm, relief 10.5; roll+60_pitch+75 0.36 s, 33.42 mm, relief 15.2; roll-60_pitch+60 0.48 s, 33.1 mm, relief 7.0 ...
- E2|hwfront|t0|p70: roll-85_pitch-90 0.16 s, 38.82 mm, relief 13.2; roll+45_pitch-15 1.32 s, 36.27 mm, relief 10.3; roll+85_pitch-75 0.4 s, 33.76 mm, relief 11.5; roll-90_pitch-60 0.52 s, 32.17 mm, relief 9.7; roll+0_pitch-60 0.4 s, 31.74 mm, relief 9.5; roll-75_pitch-85 0.24 s, 31.29 mm, relief 3.3; roll-90_pitch-85 0.24 s, 31.05 mm, relief 6.0; roll+85_pitch-60 0.5 s, 30.99 mm, relief 18.6 ...
- C0e|hwrear|t0|p55: roll+30_pitch+45 0.48 s, 35.18 mm, relief 8.7; roll-45_pitch+30 0.62 s, 34.58 mm, relief 14.3; roll-45_pitch+60 0.42 s, 34.57 mm, relief 10.5; roll+75_pitch+60 0.5 s, 33.51 mm, relief 16.0; roll+60_pitch+75 0.36 s, 32.92 mm, relief 16.4; roll+75_pitch+15 1.72 s, 32.89 mm, relief 8.1; roll-75_pitch+60 0.62 s, 32.57 mm, relief 7.7; roll+60_pitch+90 0.16 s, 32.52 mm, relief 11.5 ...
- C0e|hwfront|t0|p55: roll-85_pitch-90 0.16 s, 37.83 mm, relief 13.4; roll+45_pitch-15 1.32 s, 35.47 mm, relief 11.0; roll+85_pitch-75 0.4 s, 33.27 mm, relief 11.9; roll-90_pitch-60 0.52 s, 31.19 mm, relief 10.3; roll-75_pitch-85 0.24 s, 31.05 mm, relief 3.8; roll+85_pitch-60 0.5 s, 30.83 mm, relief 20.4; roll-90_pitch-85 0.24 s, 30.38 mm, relief 6.4; roll+0_pitch-60 0.42 s, 29.78 mm, relief 11.6 ...

### b / per-cell episode length the env WOULD have run (steps; crab_failure / no_goals; - = never in 150 steps)

| roll / pitch | -90 | -85 | -75 | -60 | -45 | -30 | -15 | +0 | +15 | +30 | +45 | +60 | +75 | +85 | +90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| -90 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |
| -85 | 1 / 1 | 1 / 8 | 1 / 14 | 1 / 12 | 1 / 5 | 1 / 6 | 1 / 5 | 1 / 6 | 1 / 6 | 1 / 6 | 1 / 6 | 1 / 6 | 1 / 5 | 1 / 11 | 1 / 1 |
| -75 | 1 / 1 | 1 / 11 | 1 / 13 | 1 / 11 | 1 / 15 | 1 / 14 | 1 / 21 | 1 / 17 | 1 / 19 | 1 / 16 | 1 / 13 | 1 / 11 | 1 / 9 | 1 / 12 | 1 / 1 |
| -60 | 1 / 1 | 1 / 12 | 1 / 16 | 1 / 16 | 1 / 27 | 1 / 38 | 1 / 89 | 1 / - | 1 / 57 | 1 / 38 | 1 / 20 | 1 / 15 | 1 / 14 | 1 / 12 | 1 / 1 |
| -45 | 1 / 1 | 1 / 11 | 1 / 15 | 1 / 19 | 1 / 22 | 1 / 27 | 1 / 65 | 1 / - | 1 / 50 | 1 / 26 | 1 / 22 | 1 / 18 | 1 / 16 | 1 / 11 | 1 / 1 |
| -30 | 1 / 1 | 1 / 11 | 1 / 15 | 1 / 21 | 1 / 24 | 1 / 30 | 1 / - | 1 / - | 1 / 59 | 1 / 30 | 1 / 24 | 1 / 21 | 1 / 15 | 1 / 11 | 1 / 1 |
| -15 | 1 / 1 | 1 / 7 | 1 / 15 | 1 / 20 | 1 / 25 | 1 / 33 | 25 / 54 | 41 / - | 26 / 60 | 1 / 33 | 1 / 25 | 1 / 21 | 1 / 15 | 1 / 8 | 1 / 1 |
| +0 | 1 / 1 | 1 / 6 | 1 / 15 | 1 / 20 | 1 / 26 | 1 / 34 | 42 / 68 | 78 / - | 47 / 71 | 1 / 36 | 1 / 25 | 1 / 20 | 1 / 15 | 1 / 7 | 1 / 1 |
| +15 | 1 / 1 | 1 / 7 | 1 / 15 | 1 / 20 | 1 / 25 | 1 / 31 | 26 / 59 | 28 / - | 25 / 56 | 1 / 33 | 1 / 25 | 1 / 21 | 1 / 16 | 1 / 9 | 1 / 1 |
| +30 | 1 / 1 | 1 / 10 | 1 / 16 | 1 / 20 | 1 / 24 | 1 / 30 | 1 / 47 | 1 / - | 1 / 60 | 1 / 29 | 1 / 24 | 1 / 20 | 1 / 16 | 1 / 10 | 1 / 1 |
| +45 | 1 / 1 | 1 / 11 | 1 / 15 | 1 / 19 | 1 / 22 | 1 / 26 | 1 / 66 | 1 / - | 1 / - | 1 / 33 | 1 / 21 | 1 / 18 | 1 / 16 | 1 / 11 | 1 / 1 |
| +60 | 1 / 1 | 1 / 12 | 1 / 15 | 1 / 16 | 1 / 20 | 1 / 40 | 1 / 70 | 1 / - | 1 / 73 | 1 / 41 | 1 / 19 | 1 / 24 | 1 / 15 | 1 / 12 | 1 / 1 |
| +75 | 1 / 1 | 1 / 12 | 1 / 14 | 1 / 11 | 1 / 13 | 1 / 15 | 1 / 19 | 1 / 20 | 1 / 18 | 1 / 15 | 1 / 13 | 1 / 11 | 1 / 10 | 1 / 12 | 1 / 1 |
| +85 | 1 / 1 | 1 / 11 | 1 / 5 | 1 / 7 | 1 / 5 | 1 / 5 | 1 / 6 | 1 / 5 | 1 / 5 | 1 / 5 | 1 / 5 | 1 / 6 | 1 / 5 | 1 / 12 | 1 / 1 |
| +90 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 | 1 / 1 |

### b / per cell: min TERRAIN (dense; * = relief-flagged on the worse side) (mm, worse side; nominal cameras)

| roll | pitch | relief max | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -90 | -90 | 34.9 | 481.3 | 500.7 | 497.5 | 358.2 | 359.9 | -24.0* | -16.0 | 489.6 | -15.7 |
| -90 | -85 | 24.9 | 483.5 | 476.6 | 492.6 | 341.0 | 327.5 | -3.3* | -31.0 | 485.2 | -30.4 |
| -90 | -75 | 27.7 | 466.0 | 471.2 | 488.3 | 333.0 | 337.5 | -27.1 | -9.0* | 469.6 | -8.8* |
| -90 | -60 | 31.4 | 484.7 | 482.7 | 491.6 | 340.8 | 335.4 | -22.6 | -31.8 | 445.6 | -31.2 |
| -90 | -45 | 40.2 | 468.8 | 482.0 | 484.9 | 340.0 | 319.9 | -15.2 | -6.8 | 470.4 | -6.3 |
| -90 | -30 | 37.7 | 283.0 | 409.8 | 447.6 | 457.7 | 459.8 | 343.9 | 130.4 | 177.2 | 130.6 |
| -90 | -15 | 35.0 | 293.4 | 421.9 | 455.5 | 447.4 | 454.4 | 405.6 | 148.6 | 187.4 | 148.2 |
| -90 | +0 | 39.0 | 284.7 | 396.6 | 458.2 | 467.3 | 458.8 | 367.9 | 125.8 | 173.9 | 126.0 |
| -90 | +15 | 38.0 | 278.5 | 407.1 | 446.1 | 459.6 | 468.4 | 417.5 | 158.4 | 171.8 | 158.0 |
| -90 | +30 | 32.3 | 202.3 | 200.7 | 196.7 | 331.4 | 323.6 | -7.9 | -20.6 | 189.2 | -20.2 |
| -90 | +45 | 36.3 | 182.8 | 180.3 | 200.2 | 344.9 | 329.8 | -20.1 | 2.2* | 174.9 | 2.6* |
| -90 | +60 | 34.7 | 173.2 | 168.9 | 186.6 | 331.4 | 323.6 | -13.4 | -19.6 | 179.0 | -19.4 |
| -90 | +75 | 29.1 | 173.3 | 180.7 | 208.3 | 357.8 | 337.3 | -27.8 | -9.7* | 172.2 | -9.3* |
| -90 | +85 | 19.9 | 194.4 | 194.0 | 199.7 | 346.4 | 344.5 | -15.5 | -12.3 | 193.1 | -11.8 |
| -90 | +90 | 25.8 | 185.7 | 203.7 | 193.4 | 344.7 | 336.9 | -6.9* | -10.0 | 186.6 | -9.6 |
| -85 | -90 | 22.5 | 500.1 | 492.3 | 485.7 | 348.4 | 343.3 | -9.1* | -38.6 | 479.9 | -37.8 |
| -85 | -85 | 36.1 | 484.0 | 476.3 | 492.9 | 358.2 | 335.5 | 1.0* | -22.9* | 487.3 | -21.8* |
| -85 | -75 | 32.7 | 474.2 | 470.9 | 497.2 | 345.0 | 330.2 | -35.0 | -20.5* | 462.0 | -19.6* |
| -85 | -60 | 38.7 | 449.6 | 463.9 | 474.6 | 337.4 | 336.3 | -27.0 | -26.6 | 444.2 | -26.1 |
| -85 | -45 | 41.3 | 468.7 | 468.9 | 475.1 | 339.9 | 326.6 | -5.4* | -4.1 | 460.2 | -3.4 |
| -85 | -30 | 32.9 | 483.4 | 489.3 | 489.6 | 341.1 | 323.0 | -16.9 | -18.5 | 469.9 | -18.1 |
| -85 | -15 | 36.1 | 278.7 | 407.7 | 448.0 | 441.7 | 438.7 | 401.1 | 141.5 | 172.8 | 141.1 |
| -85 | +0 | 38.8 | 270.8 | 399.9 | 452.8 | 441.5 | 450.1 | 398.8 | 141.7 | 164.5 | 141.6 |
| -85 | +15 | 33.6 | 287.0 | 416.1 | 464.0 | 453.7 | 454.5 | 402.5 | 146.0 | 180.6 | 145.8 |
| -85 | +30 | 39.0 | 188.6 | 185.1 | 165.8 | 302.0 | 279.9 | -12.6 | -17.9 | 201.7 | -17.6 |
| -85 | +45 | 42.9 | 187.1 | 179.6 | 198.1 | 352.1 | 337.0 | -24.8 | -21.0 | 160.2 | -20.5 |
| -85 | +60 | 39.6 | 179.5 | 194.3 | 191.1 | 346.4 | 342.4 | -6.6* | -24.1 | 166.0 | -23.6 |
| -85 | +75 | 33.8 | 174.1 | 183.6 | 190.1 | 341.6 | 332.8 | -10.4 | -24.6 | 175.0 | -24.3 |
| -85 | +85 | 22.2 | 181.9 | 189.8 | 197.6 | 336.7 | 332.3 | -33.1 | -15.7 | 203.6 | -15.0 |
| -85 | +90 | 22.3 | 193.8 | 202.9 | 189.4 | 337.4 | 337.5 | -11.2 | -26.5 | 196.0 | -25.9 |
| -75 | -90 | 22.1 | 482.7 | 473.4 | 481.8 | 337.2 | 342.7 | 0.4* | -11.8 | 483.8 | -11.3 |
| -75 | -85 | 27.5 | 481.9 | 473.0 | 495.8 | 350.8 | 354.7 | -28.6 | -31.5 | 489.9 | -31.1 |
| -75 | -75 | 24.4 | 456.8 | 444.2 | 472.3 | 354.8 | 334.9 | -19.9 | -5.7* | 448.1 | -5.0* |
| -75 | -60 | 34.5 | 460.4 | 461.1 | 477.0 | 326.6 | 315.5 | -16.7 | -24.0 | 441.7 | -23.7 |
| -75 | -45 | 37.6 | 477.6 | 480.5 | 500.4 | 345.8 | 331.4 | -20.1 | -14.3 | 454.7 | -13.6 |
| -75 | -30 | 37.4 | 480.9 | 466.1 | 472.4 | 333.1 | 336.0 | -23.6 | -13.3 | 469.5 | -12.8 |
| -75 | -15 | 35.9 | 403.7 | 334.7 | 369.9 | 334.3 | 260.2 | -20.2 | -13.5 | 432.4 | -13.3 |
| -75 | +0 | 38.8 | 344.3 | 270.4 | 234.5 | 239.9 | 139.9 | 386.8 | 627.4 | 401.9 | 626.4 |
| -75 | +15 | 36.8 | 334.9 | 258.2 | 209.0 | 193.0 | 105.1 | 229.9 | 489.4 | 407.4 | 488.5 |
| -75 | +30 | 34.5 | 169.9 | 175.8 | 186.6 | 336.2 | 322.7 | -32.1 | -18.4 | 165.5 | -17.8 |
| -75 | +45 | 39.9 | 189.0 | 183.2 | 192.1 | 336.8 | 329.3 | -11.8* | -0.9* | 176.5 | -0.5* |
| -75 | +60 | 28.8 | 179.5 | 190.6 | 200.7 | 361.0 | 342.8 | -13.1* | -32.9 | 178.9 | -32.6 |
| -75 | +75 | 32.1 | 184.7 | 179.6 | 191.7 | 334.6 | 316.2 | -6.8* | -12.2 | 162.7 | -12.0 |
| -75 | +85 | 28.6 | 206.0 | 188.4 | 194.9 | 348.9 | 337.3 | -26.2 | 5.5* | 201.0 | 6.4* |
| -75 | +90 | 26.9 | 208.7 | 191.9 | 182.9 | 345.6 | 332.3 | -27.5 | 0.6* | 193.5 | 1.1* |
| -60 | -90 | 25.2 | 496.1 | 486.1 | 487.6 | 342.8 | 326.2 | -12.1* | -8.4 | 485.5 | -7.9 |
| -60 | -85 | 38.2 | 474.4 | 484.0 | 479.2 | 331.0 | 316.4 | -27.2 | -30.4 | 484.8 | -29.7 |
| -60 | -75 | 32.5 | 478.8 | 462.5 | 477.2 | 330.2 | 321.3 | -19.7 | -20.5 | 473.0 | -19.9 |
| -60 | -60 | 34.8 | 480.1 | 473.0 | 483.1 | 347.1 | 329.4 | -17.8 | -20.5 | 459.2 | -20.0 |
| -60 | -45 | 44.8 | 469.8 | 433.4 | 479.5 | 335.6 | 326.1 | -8.4* | -29.7 | 458.7 | -29.2 |
| -60 | -30 | 36.0 | 465.0 | 469.7 | 476.8 | 320.6 | 328.5 | -11.8* | -9.2* | 459.4 | -8.8* |
| -60 | -15 | 44.5 | 411.2 | 327.3 | 380.7 | 336.4 | 276.5 | -6.9 | -15.3 | 456.9 | -14.6 |
| -60 | +0 | 34.8 | 335.4 | 256.4 | 216.8 | 263.5 | 165.4 | 240.3 | 489.3 | 411.6 | 488.4 |
| -60 | +15 | 44.8 | 203.0 | 189.8 | 198.1 | 342.1 | 289.1 | -28.7 | 7.4 | 176.8 | 7.9 |
| -60 | +30 | 33.2 | 191.8 | 176.6 | 191.9 | 336.4 | 315.3 | -17.2* | -23.4 | 184.1 | -23.0 |
| -60 | +45 | 31.8 | 180.1 | 182.7 | 191.0 | 340.9 | 333.6 | -11.6 | -26.1 | 169.5 | -25.8 |
| -60 | +60 | 36.6 | 187.9 | 176.0 | 195.1 | 346.0 | 328.7 | -10.4* | -32.8 | 190.6 | -32.1 |
| -60 | +75 | 27.8 | 186.5 | 184.2 | 195.8 | 344.3 | 321.9 | -30.5 | -15.6 | 185.7 | -15.1 |
| -60 | +85 | 32.5 | 205.1 | 196.7 | 196.5 | 343.9 | 353.5 | -18.3* | -6.2* | 211.1 | -5.8* |
| -60 | +90 | 24.1 | 206.4 | 205.1 | 208.1 | 343.8 | 346.4 | -18.0* | 6.6 | 190.0 | 7.1 |
| -45 | -90 | 31.4 | 495.8 | 494.3 | 509.0 | 350.4 | 341.5 | -21.0 | -27.7 | 493.4 | -27.1 |
| -45 | -85 | 27.1 | 497.3 | 485.7 | 497.4 | 344.0 | 336.1 | -25.1 | -11.5 | 498.9 | -10.7 |
| -45 | -75 | 23.2 | 453.4 | 470.7 | 466.1 | 345.4 | 327.9 | -19.3 | -13.6* | 474.4 | -12.6* |
| -45 | -60 | 48.9 | 475.0 | 472.1 | 477.4 | 339.8 | 305.8 | -25.7 | -13.2* | 455.5 | -12.8* |
| -45 | -45 | 22.3 | 462.1 | 461.5 | 487.1 | 353.9 | 340.9 | -5.9* | -12.6 | 458.3 | -12.0 |
| -45 | -30 | 32.6 | 456.2 | 463.4 | 487.8 | 343.7 | 328.3 | -33.5 | -19.2 | 450.8 | -19.0 |
| -45 | -15 | 31.3 | 496.1 | 410.9 | 419.4 | 329.7 | 292.2 | -13.1 | -18.2 | 458.8 | -17.9 |
| -45 | +0 | 41.6 | 348.8 | 244.7 | 212.3 | 236.2 | 152.8 | 323.1 | 580.1 | 448.4 | 579.3 |
| -45 | +15 | 33.9 | 206.7 | 187.0 | 173.3 | 332.9 | 280.2 | -28.8 | -9.5 | 180.7 | -8.8* |
| -45 | +30 | 33.4 | 163.5 | 181.2 | 200.2 | 323.0 | 308.7 | -3.0* | -35.2 | 152.0 | -34.6 |
| -45 | +45 | 32.2 | 174.7 | 158.9 | 194.2 | 342.7 | 319.2 | -6.2* | -29.7 | 153.9 | -29.2 |
| -45 | +60 | 20.7 | 174.1 | 174.8 | 187.4 | 341.6 | 324.7 | -22.7 | -35.1 | 171.0 | -34.6 |
| -45 | +75 | 28.2 | 175.2 | 187.1 | 186.5 | 335.8 | 318.4 | -27.4 | -24.1 | 186.7 | -23.7 |
| -45 | +85 | 23.9 | 190.8 | 195.6 | 197.9 | 335.6 | 344.0 | -31.9 | -21.7 | 185.0 | -21.3 |
| -45 | +90 | 35.1 | 207.7 | 202.4 | 196.4 | 344.5 | 335.5 | -31.4 | -29.2 | 197.3 | -28.6 |
| -30 | -90 | 20.3 | 489.2 | 480.9 | 488.0 | 348.3 | 331.3 | -6.6* | -4.0* | 473.1 | -2.9* |
| -30 | -85 | 22.1 | 486.1 | 484.8 | 486.2 | 333.5 | 339.4 | -30.9 | -9.5* | 484.3 | -9.3* |
| -30 | -75 | 17.6 | 487.3 | 481.6 | 474.2 | 332.1 | 324.2 | -29.5 | -24.2 | 479.0 | -23.7 |
| -30 | -60 | 34.5 | 469.7 | 465.3 | 475.5 | 331.8 | 314.0 | -27.2 | -16.7 | 462.9 | -16.2 |
| -30 | -45 | 34.1 | 484.7 | 468.2 | 494.0 | 341.8 | 339.3 | -5.3* | -6.6* | 442.7 | -6.4* |
| -30 | -30 | 33.3 | 288.5 | 417.9 | 461.6 | 338.0 | 326.3 | -17.3 | -21.9 | 181.4 | -21.3 |
| -30 | -15 | 25.7 | 561.1 | 451.8 | 421.2 | 355.9 | 275.3 | 264.8 | 481.4 | 641.3 | 480.4 |
| -30 | +0 | 27.9 | 400.0 | 276.1 | 235.7 | 281.8 | 198.6 | 348.5 | 600.2 | 498.5 | 599.2 |
| -30 | +15 | 33.4 | 194.2 | 192.7 | 178.3 | 332.4 | 291.8 | -17.7 | -3.9* | 190.2 | -3.3* |
| -30 | +30 | 31.5 | 184.1 | 193.0 | 184.7 | 337.0 | 313.7 | 0.1* | 0.9* | 190.5 | 1.3* |
| -30 | +45 | 31.0 | 187.8 | 186.0 | 190.3 | 342.3 | 337.8 | 0.5* | -13.3 | 192.5 | -12.4 |
| -30 | +60 | 33.4 | 187.4 | 185.6 | 198.0 | 349.3 | 334.9 | -8.1* | -23.3 | 184.9 | -22.5 |
| -30 | +75 | 32.2 | 182.7 | 180.3 | 191.2 | 334.2 | 320.1 | -21.3 | -20.5 | 192.5 | -20.2 |
| -30 | +85 | 14.7 | 194.7 | 196.4 | 186.4 | 339.5 | 333.0 | -24.3 | -18.0 | 198.9 | -17.5 |
| -30 | +90 | 25.1 | 190.1 | 184.6 | 198.0 | 346.5 | 333.8 | -32.2 | -10.3 | 187.3 | -9.8 |
| -15 | -90 | 17.7 | 501.0 | 476.1 | 488.8 | 359.9 | 339.6 | -20.9 | -0.7* | 491.1 | -0.2* |
| -15 | -85 | 28.2 | 476.4 | 478.7 | 489.1 | 349.2 | 339.6 | -31.3 | -6.4* | 479.3 | -5.9* |
| -15 | -75 | 31.2 | 488.5 | 481.9 | 482.3 | 330.6 | 326.2 | -36.4 | -19.2 | 483.5 | -19.0 |
| -15 | -60 | 31.6 | 487.6 | 481.9 | 483.1 | 325.6 | 326.9 | -36.7 | -28.3 | 465.6 | -27.6 |
| -15 | -45 | 37.6 | 299.7 | 425.9 | 465.6 | 334.1 | 295.7 | -36.0 | -28.3 | 193.8 | -28.0 |
| -15 | -30 | 44.0 | 287.8 | 415.2 | 439.1 | 326.7 | 299.2 | -8.4 | -5.6* | 184.7 | -5.3* |
| -15 | -15 | 35.0 | 479.4 | 450.7 | 439.6 | 302.0 | 279.8 | -30.1 | -13.8 | 418.5 | -13.3 |
| -15 | +0 | 27.4 | 416.2 | 284.2 | 234.5 | 244.5 | 161.7 | 317.8 | 580.6 | 520.7 | 579.6 |
| -15 | +15 | 32.2 | 193.8 | 186.9 | 168.4 | 320.8 | 294.7 | -22.6 | -15.9* | 187.8 | -15.2* |
| -15 | +30 | 32.5 | 204.1 | 183.1 | 198.2 | 332.6 | 320.5 | -15.2 | -18.5 | 186.2 | -18.0 |
| -15 | +45 | 35.0 | 191.5 | 191.5 | 177.5 | 321.0 | 313.2 | -6.0* | -22.8 | 185.6 | -22.7 |
| -15 | +60 | 29.0 | 202.1 | 178.2 | 176.0 | 334.7 | 309.1 | -3.1* | -11.3* | 193.0 | -11.2* |
| -15 | +75 | 28.6 | 194.3 | 181.1 | 189.0 | 338.4 | 338.2 | -15.2* | -26.5 | 191.6 | -26.0 |
| -15 | +85 | 19.6 | 194.7 | 192.7 | 199.8 | 340.2 | 344.2 | 0.8* | -16.1 | 194.9 | -15.5 |
| -15 | +90 | 27.3 | 196.7 | 182.7 | 197.3 | 344.7 | 354.1 | -25.3 | -27.2 | 197.7 | -26.7 |
| +0 | -90 | 17.2 | 498.7 | 489.8 | 499.0 | 355.7 | 348.0 | -15.4 | 0.4* | 493.4 | 0.7* |
| +0 | -85 | 29.0 | 484.8 | 483.5 | 485.0 | 338.0 | 341.8 | -8.4* | -15.3 | 484.1 | -14.9 |
| +0 | -75 | 30.5 | 479.5 | 484.4 | 484.3 | 337.1 | 337.3 | -19.5 | -12.9* | 483.9 | -12.8* |
| +0 | -60 | 25.2 | 486.8 | 491.2 | 476.8 | 322.8 | 313.5 | -26.8 | -30.7 | 467.4 | -29.8 |
| +0 | -45 | 38.6 | 481.7 | 478.5 | 468.6 | 323.1 | 301.8 | -30.7 | -28.6 | 458.5 | -28.1 |
| +0 | -30 | 39.1 | 280.5 | 409.0 | 458.7 | 326.3 | 314.9 | -13.1 | -25.1 | 171.9 | -24.7 |
| +0 | -15 | 36.8 | 293.9 | 422.7 | 454.0 | 314.3 | 300.6 | -2.6* | -17.8* | 185.5 | -17.2* |
| +0 | +0 | 27.0 | 424.1 | 295.0 | 246.6 | 260.4 | 189.2 | 281.1 | 537.9 | 526.5 | 537.0 |
| +0 | +15 | 31.6 | 204.8 | 185.9 | 173.3 | 328.9 | 304.0 | -9.7 | -9.9 | 184.7 | -9.5 |
| +0 | +30 | 33.1 | 210.6 | 191.8 | 176.5 | 316.9 | 313.4 | -20.6 | -26.9 | 182.5 | -26.3 |
| +0 | +45 | 30.3 | 196.8 | 186.6 | 189.3 | 324.6 | 319.7 | -30.1 | -24.4 | 173.8 | -24.1 |
| +0 | +60 | 27.2 | 193.1 | 198.6 | 190.8 | 332.4 | 322.7 | -7.3 | -27.5 | 188.9 | -26.9 |
| +0 | +75 | 31.0 | 188.9 | 190.7 | 196.3 | 337.6 | 329.1 | -29.5 | -31.7 | 186.1 | -31.2 |
| +0 | +85 | 29.3 | 197.7 | 199.7 | 203.0 | 348.0 | 338.9 | -5.6* | -25.0 | 192.8 | -24.2 |
| +0 | +90 | 20.0 | 201.9 | 192.2 | 193.4 | 342.7 | 339.1 | -11.9 | 2.3* | 201.8 | 2.7* |
| +15 | -90 | 24.3 | 484.9 | 481.6 | 492.9 | 353.5 | 351.9 | -33.9 | -1.5* | 495.3 | -1.1* |
| +15 | -85 | 34.6 | 477.9 | 470.0 | 491.1 | 342.2 | 339.2 | -17.9 | -17.9 | 491.1 | -17.2 |
| +15 | -75 | 23.4 | 478.0 | 469.7 | 476.4 | 331.1 | 309.7 | -17.6 | -22.7 | 479.9 | -22.2 |
| +15 | -60 | 32.5 | 481.3 | 486.5 | 483.2 | 342.6 | 331.1 | -10.5* | -8.3 | 462.6 | -7.9* |
| +15 | -45 | 41.7 | 283.2 | 411.9 | 455.8 | 337.2 | 322.3 | -31.1 | 1.4* | 176.7 | 1.9* |
| +15 | -30 | 29.7 | 289.8 | 415.4 | 448.8 | 323.6 | 299.4 | -22.7 | -23.2 | 185.8 | -23.0 |
| +15 | -15 | 35.9 | 486.5 | 470.2 | 431.3 | 301.3 | 264.5 | -23.4 | -17.5 | 459.3 | -17.2 |
| +15 | +0 | 28.6 | 392.4 | 262.6 | 202.6 | 218.0 | 124.4 | 298.2 | 555.7 | 492.5 | 554.8 |
| +15 | +15 | 33.1 | 197.7 | 190.9 | 185.2 | 328.0 | 288.9 | -27.3 | -29.2 | 183.6 | -28.8 |
| +15 | +30 | 48.1 | 197.9 | 187.9 | 190.2 | 327.1 | 291.5 | -14.7 | -11.1 | 182.0 | -10.7 |
| +15 | +45 | 48.0 | 183.1 | 176.2 | 189.8 | 333.8 | 301.3 | -11.4 | -31.8 | 192.6 | -31.6 |
| +15 | +60 | 24.0 | 199.1 | 192.9 | 192.8 | 351.0 | 325.3 | -17.6 | -9.4* | 201.7 | -8.8* |
| +15 | +75 | 22.2 | 199.0 | 176.3 | 188.1 | 331.2 | 330.5 | -15.2* | -2.7* | 197.7 | -2.4* |
| +15 | +85 | 30.2 | 178.0 | 191.6 | 195.6 | 349.9 | 345.1 | -13.0* | -17.0 | 189.3 | -16.9 |
| +15 | +90 | 27.3 | 195.7 | 190.4 | 188.3 | 333.3 | 350.8 | -35.1 | -5.1* | 209.2 | -4.3* |
| +30 | -90 | 21.3 | 482.1 | 486.4 | 488.0 | 341.1 | 328.1 | -15.7* | -24.7 | 492.7 | -24.3 |
| +30 | -85 | 28.3 | 476.1 | 491.1 | 488.3 | 349.3 | 338.3 | -25.5 | -26.8 | 493.8 | -26.1 |
| +30 | -75 | 31.0 | 475.8 | 472.6 | 484.9 | 335.9 | 342.2 | -30.3 | -21.8 | 472.7 | -21.2 |
| +30 | -60 | 29.3 | 470.4 | 480.0 | 487.2 | 335.0 | 321.3 | -25.3 | -8.0 | 473.8 | -7.3 |
| +30 | -45 | 28.5 | 461.9 | 466.7 | 481.6 | 330.0 | 331.2 | -25.7 | -25.5 | 473.1 | -25.2 |
| +30 | -30 | 33.5 | 276.2 | 405.2 | 455.2 | 337.9 | 299.4 | -12.7* | -14.5 | 167.7 | -14.0 |
| +30 | -15 | 36.9 | 281.8 | 410.2 | 413.2 | 337.2 | 269.0 | -19.3 | -28.7 | 176.3 | -28.0 |
| +30 | +0 | 25.3 | 400.6 | 284.3 | 267.3 | 283.0 | 202.7 | 352.2 | 593.4 | 502.3 | 592.4 |
| +30 | +15 | 32.1 | 196.7 | 181.4 | 171.7 | 317.1 | 266.0 | -30.6 | -28.8 | 181.9 | -28.7 |
| +30 | +30 | 32.5 | 208.7 | 190.8 | 181.8 | 325.7 | 294.8 | -14.4* | -23.8 | 177.0 | -23.3 |
| +30 | +45 | 29.1 | 195.3 | 190.4 | 200.9 | 345.6 | 341.5 | -29.2 | -35.7 | 197.2 | -35.2 |
| +30 | +60 | 33.7 | 199.2 | 172.9 | 203.8 | 340.9 | 329.4 | -16.3 | -23.5 | 195.8 | -23.3 |
| +30 | +75 | 24.4 | 187.2 | 182.2 | 183.9 | 335.2 | 321.9 | -33.6 | -9.1 | 194.0 | -8.5 |
| +30 | +85 | 23.9 | 196.3 | 204.6 | 200.5 | 350.9 | 336.8 | -23.5 | -10.1 | 199.2 | -9.6 |
| +30 | +90 | 23.2 | 205.8 | 197.1 | 198.0 | 344.6 | 349.5 | 7.1 | -8.4 | 200.0 | -8.2 |
| +45 | -90 | 27.8 | 481.2 | 482.1 | 493.9 | 346.3 | 345.5 | -21.6 | -10.7 | 477.6 | -10.2* |
| +45 | -85 | 40.8 | 483.0 | 483.2 | 479.8 | 344.9 | 333.2 | -0.1* | -25.0 | 488.1 | -24.6 |
| +45 | -75 | 29.8 | 462.9 | 470.1 | 479.2 | 331.8 | 334.5 | -23.0 | -23.1 | 463.4 | -22.7 |
| +45 | -60 | 27.5 | 289.7 | 415.7 | 439.6 | 342.5 | 338.5 | -8.0* | -25.5 | 183.8 | -25.3 |
| +45 | -45 | 32.1 | 452.7 | 446.8 | 478.6 | 331.7 | 316.5 | -30.2 | -28.9 | 455.7 | -28.5 |
| +45 | -30 | 35.2 | 473.5 | 477.8 | 470.5 | 336.1 | 327.4 | -28.0 | -21.4 | 460.4 | -20.9 |
| +45 | -15 | 34.4 | 486.7 | 396.9 | 396.3 | 332.3 | 266.3 | -29.0 | -36.1 | 457.7 | -35.5 |
| +45 | +0 | 36.9 | 305.1 | 220.2 | 260.6 | 240.9 | 163.0 | 246.0 | 494.9 | 370.2 | 493.9 |
| +45 | +15 | 37.2 | 342.7 | 267.3 | 257.5 | 335.7 | 239.7 | 174.0 | 347.3 | 435.8 | 348.2 |
| +45 | +30 | 35.0 | 194.0 | 173.7 | 195.4 | 347.6 | 313.1 | -24.9 | -17.0 | 184.1 | -16.1 |
| +45 | +45 | 29.6 | 187.1 | 196.9 | 188.9 | 339.0 | 350.5 | -9.0* | -19.8 | 181.8 | -19.8 |
| +45 | +60 | 35.0 | 162.8 | 180.4 | 186.8 | 338.6 | 330.6 | 3.8* | -21.0 | 179.9 | -20.6 |
| +45 | +75 | 33.9 | 181.5 | 186.9 | 183.8 | 338.0 | 332.6 | -27.1 | -21.7 | 182.0 | -21.3 |
| +45 | +85 | 26.1 | 194.7 | 187.7 | 196.4 | 346.7 | 339.7 | -33.1 | -21.8 | 186.9 | -20.8 |
| +45 | +90 | 10.9 | 197.1 | 197.9 | 193.2 | 335.1 | 341.2 | -10.6 | -23.3 | 204.4 | -22.8 |
| +60 | -90 | 20.4 | 481.7 | 488.3 | 486.9 | 342.6 | 328.0 | -28.8 | -12.7 | 506.7 | -12.2 |
| +60 | -85 | 22.5 | 481.6 | 466.0 | 492.4 | 346.6 | 327.1 | -19.4 | -4.2 | 485.7 | -3.8* |
| +60 | -75 | 26.6 | 455.9 | 472.3 | 485.3 | 348.2 | 331.8 | -20.0 | -27.6 | 469.4 | -27.0 |
| +60 | -60 | 38.7 | 461.9 | 474.7 | 484.1 | 338.8 | 320.9 | -15.5 | -9.9* | 451.3 | -9.6* |
| +60 | -45 | 29.8 | 460.5 | 457.8 | 478.3 | 336.4 | 326.1 | -6.6* | -17.6 | 452.0 | -17.0 |
| +60 | -30 | 33.7 | 459.5 | 446.4 | 475.6 | 339.1 | 319.1 | -31.9 | -24.6 | 474.3 | -24.2 |
| +60 | -15 | 37.4 | 457.4 | 369.7 | 412.0 | 338.1 | 278.8 | -23.0 | -1.1* | 440.4 | -0.5* |
| +60 | +0 | 39.0 | 302.0 | 235.0 | 197.0 | 185.8 | 112.0 | 237.0 | 493.8 | 356.9 | 492.9 |
| +60 | +15 | 39.7 | 208.8 | 185.1 | 188.3 | 325.3 | 276.3 | -31.6 | -7.3 | 172.2 | -7.1 |
| +60 | +30 | 37.7 | 186.4 | 152.3 | 198.4 | 347.3 | 320.2 | -6.6 | 24.0 | 157.0 | 24.5 |
| +60 | +45 | 33.4 | 173.6 | 186.2 | 186.7 | 336.6 | 334.4 | -17.1 | -25.3 | 189.6 | -24.8 |
| +60 | +60 | 39.8 | 191.0 | 185.3 | 182.8 | 340.2 | 323.8 | -15.8 | -30.1 | 181.1 | -29.9 |
| +60 | +75 | 25.9 | 178.5 | 189.4 | 195.8 | 344.3 | 338.2 | -14.6* | -33.5 | 178.7 | -32.9 |
| +60 | +85 | 21.0 | 184.1 | 187.6 | 192.5 | 345.6 | 323.2 | -26.6 | -32.7 | 191.9 | -32.4 |
| +60 | +90 | 17.0 | 193.9 | 198.1 | 195.4 | 338.5 | 340.8 | -27.1 | -33.2 | 190.1 | -32.5 |
| +75 | -90 | 21.4 | 484.2 | 476.0 | 480.8 | 340.8 | 319.3 | -11.2 | -20.7 | 488.2 | -20.0 |
| +75 | -85 | 32.0 | 470.5 | 494.0 | 496.9 | 344.0 | 343.5 | -18.1 | -29.3 | 474.4 | -28.7 |
| +75 | -75 | 33.9 | 451.6 | 457.8 | 480.1 | 335.0 | 340.7 | -12.6 | -18.0 | 461.1 | -17.5 |
| +75 | -60 | 36.1 | 464.0 | 487.9 | 497.4 | 335.3 | 330.3 | -21.3 | -8.6* | 452.5 | -8.1* |
| +75 | -45 | 38.2 | 460.9 | 447.5 | 482.3 | 342.3 | 323.5 | -14.3 | -24.6 | 472.5 | -23.9 |
| +75 | -30 | 44.9 | 453.9 | 447.9 | 463.6 | 332.2 | 314.7 | -25.7 | -26.7 | 455.9 | -26.3 |
| +75 | -15 | 36.4 | 378.0 | 272.6 | 234.7 | 270.1 | 188.0 | 150.1 | 360.6 | 456.7 | 361.6 |
| +75 | +0 | 34.7 | 291.9 | 206.6 | 241.1 | 266.5 | 161.4 | 393.3 | 663.1 | 345.0 | 662.1 |
| +75 | +15 | 37.0 | 198.3 | 195.2 | 196.0 | 343.2 | 320.0 | -9.4 | -33.5 | 184.1 | -32.9 |
| +75 | +30 | 45.6 | 183.3 | 164.5 | 183.4 | 338.1 | 336.7 | -18.3 | -32.5 | 184.8 | -32.2 |
| +75 | +45 | 40.2 | 194.8 | 193.5 | 177.5 | 326.9 | 316.4 | -11.0* | -10.2 | 183.3 | -9.6* |
| +75 | +60 | 40.7 | 169.7 | 184.7 | 190.3 | 341.3 | 324.9 | -15.6 | -34.0 | 188.4 | -33.5 |
| +75 | +75 | 28.8 | 183.8 | 186.6 | 192.4 | 344.2 | 331.6 | -32.4 | -13.5 | 182.1 | -12.9 |
| +75 | +85 | 26.6 | 202.4 | 197.1 | 208.0 | 355.9 | 351.6 | -15.7* | -24.3 | 207.7 | -23.6 |
| +75 | +90 | 26.8 | 196.9 | 186.2 | 174.6 | 331.6 | 322.9 | -26.8 | -15.7 | 205.6 | -15.1 |
| +85 | -90 | 31.0 | 475.1 | 469.0 | 479.9 | 338.5 | 339.8 | -27.0 | -11.4* | 473.8 | -11.1* |
| +85 | -85 | 26.9 | 480.1 | 479.2 | 491.3 | 338.5 | 346.2 | -9.5 | -28.2 | 478.4 | -27.8 |
| +85 | -75 | 27.5 | 479.1 | 468.9 | 493.5 | 340.1 | 344.0 | -16.5 | -33.6 | 458.1 | -33.3 |
| +85 | -60 | 33.4 | 458.5 | 477.3 | 493.4 | 333.7 | 340.9 | -15.4 | -31.0 | 451.3 | -30.8 |
| +85 | -45 | 27.0 | 469.2 | 471.3 | 479.8 | 335.2 | 328.5 | -23.1 | -25.5 | 444.0 | -24.7 |
| +85 | -30 | 42.7 | 486.9 | 466.9 | 459.5 | 324.2 | 306.2 | -4.8* | -27.8 | 442.1 | -27.1 |
| +85 | -15 | 34.3 | 301.0 | 430.4 | 448.7 | 457.4 | 452.5 | 422.4 | 166.0 | 194.4 | 165.7 |
| +85 | +0 | 40.4 | 289.6 | 417.8 | 466.1 | 463.0 | 465.7 | 408.0 | 151.5 | 183.6 | 151.3 |
| +85 | +15 | 40.6 | 281.0 | 411.3 | 449.1 | 462.7 | 461.1 | 394.5 | 136.3 | 174.7 | 135.9 |
| +85 | +30 | 42.4 | 183.3 | 188.6 | 196.8 | 356.4 | 322.7 | -34.5 | -17.5 | 186.4 | -16.8 |
| +85 | +45 | 33.4 | 188.4 | 177.7 | 187.9 | 338.4 | 333.7 | -26.7 | -13.5* | 180.8 | -13.1* |
| +85 | +60 | 49.4 | 183.7 | 162.6 | 191.4 | 331.9 | 323.9 | -24.9 | -28.2 | 165.1 | -27.8 |
| +85 | +75 | 29.9 | 181.1 | 166.5 | 211.9 | 356.7 | 346.5 | -8.4 | -16.0 | 175.6 | -15.5 |
| +85 | +85 | 24.2 | 184.3 | 195.2 | 191.1 | 340.3 | 337.7 | -11.0 | -17.8* | 188.5 | -17.1* |
| +85 | +90 | 40.8 | 195.0 | 194.6 | 192.4 | 342.5 | 354.1 | -22.0 | -15.5 | 204.2 | -15.0 |
| +90 | -90 | 25.7 | 503.3 | 504.8 | 492.9 | 348.2 | 346.0 | -25.1* | 0.0* | 490.5 | 0.7* |
| +90 | -85 | 26.1 | 489.2 | 468.3 | 490.8 | 345.9 | 350.9 | -6.8* | -14.1 | 474.6 | -13.5 |
| +90 | -75 | 41.4 | 456.9 | 458.2 | 472.4 | 338.3 | 326.3 | -26.5 | -22.3 | 469.1 | -21.8 |
| +90 | -60 | 49.8 | 467.0 | 474.9 | 475.8 | 330.5 | 326.6 | -27.6 | -20.6 | 444.2 | -19.7 |
| +90 | -45 | 38.6 | 488.6 | 472.2 | 463.2 | 322.9 | 311.6 | -15.6 | -13.8 | 442.5 | -13.3 |
| +90 | -30 | 31.8 | 477.7 | 482.7 | 471.6 | 331.8 | 307.4 | -23.3 | -18.5 | 438.9 | -18.1 |
| +90 | -15 | 28.8 | 289.5 | 418.3 | 459.2 | 462.9 | 452.9 | 402.8 | 150.6 | 182.9 | 150.6 |
| +90 | +0 | 38.0 | 291.2 | 420.6 | 459.4 | 465.2 | 466.8 | 422.5 | 167.1 | 185.4 | 166.9 |
| +90 | +15 | 40.3 | 292.3 | 421.3 | 476.2 | 474.8 | 469.7 | 421.8 | 164.8 | 185.8 | 164.4 |
| +90 | +30 | 38.2 | 295.1 | 424.1 | 472.9 | 472.9 | 458.9 | 370.3 | 127.3 | 190.0 | 127.3 |
| +90 | +45 | 34.6 | 174.1 | 190.1 | 192.7 | 344.6 | 342.7 | -19.6 | -9.4 | 163.3 | -8.8 |
| +90 | +60 | 34.7 | 182.4 | 168.6 | 206.2 | 333.2 | 339.9 | -14.5 | -8.3* | 166.7 | -8.1* |
| +90 | +75 | 29.4 | 168.5 | 182.3 | 189.2 | 337.6 | 339.1 | -22.0 | -30.3 | 179.1 | -29.9 |
| +90 | +85 | 20.9 | 195.5 | 193.0 | 187.9 | 340.6 | 331.1 | -15.1 | 7.5 | 185.4 | 8.0 |
| +90 | +90 | 26.3 | 212.1 | 190.5 | 203.6 | 352.0 | 340.3 | -20.6 | -19.8 | 191.2 | -19.1 |

### b / per cell: min TERRAIN corner (mm, worse side; nominal cameras)

| roll | pitch | relief max | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -90 | -90 | 34.9 | 481.3 | 500.7 | 497.5 | 358.2 | 359.9 | -24.0 | -16.0 | 489.6 | -15.7 |
| -90 | -85 | 24.9 | 485.2 | 476.7 | 492.6 | 341.0 | 328.5 | -3.3 | -31.0 | 485.3 | -30.4 |
| -90 | -75 | 27.7 | 466.0 | 471.2 | 488.3 | 333.0 | 337.5 | -27.1 | -9.0 | 469.6 | -8.8 |
| -90 | -60 | 31.4 | 484.7 | 482.7 | 491.6 | 343.0 | 335.4 | -22.6 | -31.8 | 445.6 | -31.2 |
| -90 | -45 | 40.2 | 468.8 | 482.0 | 485.7 | 340.0 | 320.4 | -15.2 | -6.8 | 470.4 | -6.3 |
| -90 | -30 | 37.7 | 283.0 | 409.8 | 447.6 | 457.9 | 460.5 | 343.9 | 130.4 | 177.2 | 130.6 |
| -90 | -15 | 35.0 | 293.4 | 422.6 | 455.5 | 447.4 | 454.6 | 405.6 | 148.6 | 187.4 | 148.2 |
| -90 | +0 | 39.0 | 284.7 | 396.7 | 458.2 | 467.3 | 458.8 | 367.9 | 125.8 | 173.9 | 126.0 |
| -90 | +15 | 38.0 | 278.5 | 407.1 | 446.1 | 460.9 | 468.4 | 417.5 | 158.4 | 171.8 | 158.0 |
| -90 | +30 | 32.3 | 202.3 | 200.7 | 196.7 | 331.4 | 323.6 | -7.9 | -20.6 | 189.2 | -20.2 |
| -90 | +45 | 36.3 | 182.8 | 180.4 | 200.2 | 345.6 | 330.1 | -20.1 | 2.2 | 174.9 | 2.6 |
| -90 | +60 | 34.7 | 173.2 | 168.9 | 186.6 | 331.4 | 323.6 | -13.4 | -19.6 | 179.0 | -19.4 |
| -90 | +75 | 29.1 | 174.5 | 180.7 | 208.3 | 357.8 | 337.3 | -21.5 | -9.7 | 172.2 | -9.3 |
| -90 | +85 | 19.9 | 194.4 | 194.0 | 199.7 | 346.4 | 344.5 | -15.5 | -12.3 | 193.1 | -11.8 |
| -90 | +90 | 25.8 | 185.7 | 203.7 | 193.4 | 344.7 | 336.9 | -6.9 | -10.0 | 186.6 | -9.6 |
| -85 | -90 | 22.5 | 500.1 | 492.3 | 485.8 | 348.4 | 344.1 | -9.1 | -38.6 | 481.0 | -37.8 |
| -85 | -85 | 36.1 | 484.0 | 476.3 | 492.9 | 358.2 | 335.5 | 1.0 | -22.9 | 487.5 | -21.8 |
| -85 | -75 | 32.7 | 474.2 | 470.9 | 497.2 | 345.0 | 330.2 | -33.8 | -20.5 | 462.0 | -19.6 |
| -85 | -60 | 38.7 | 449.6 | 464.2 | 474.6 | 337.4 | 336.9 | -27.0 | -21.2 | 444.2 | -21.0 |
| -85 | -45 | 41.3 | 468.7 | 468.9 | 475.1 | 340.3 | 326.6 | -5.2 | -4.1 | 460.2 | -3.4 |
| -85 | -30 | 32.9 | 483.4 | 489.3 | 489.6 | 341.1 | 323.0 | -16.9 | -18.5 | 470.7 | -18.1 |
| -85 | -15 | 36.1 | 278.7 | 407.7 | 448.4 | 442.2 | 438.7 | 401.1 | 141.5 | 172.8 | 141.1 |
| -85 | +0 | 38.8 | 270.9 | 400.0 | 452.8 | 442.8 | 450.1 | 398.8 | 142.2 | 164.6 | 142.4 |
| -85 | +15 | 33.6 | 287.0 | 416.1 | 464.0 | 453.7 | 454.5 | 402.9 | 146.6 | 180.6 | 146.4 |
| -85 | +30 | 39.0 | 188.6 | 185.1 | 165.8 | 302.0 | 280.3 | -12.6 | -17.9 | 201.7 | -17.6 |
| -85 | +45 | 42.9 | 187.1 | 179.6 | 198.1 | 352.1 | 337.0 | -24.8 | -21.0 | 160.2 | -20.5 |
| -85 | +60 | 39.6 | 179.5 | 194.3 | 191.2 | 346.4 | 342.4 | -6.5 | -22.3 | 166.0 | -22.0 |
| -85 | +75 | 33.8 | 174.1 | 183.6 | 190.1 | 342.6 | 332.8 | -10.4 | -24.6 | 175.0 | -24.3 |
| -85 | +85 | 22.2 | 181.9 | 189.8 | 197.6 | 336.7 | 333.2 | -33.1 | -15.7 | 203.6 | -15.0 |
| -85 | +90 | 22.3 | 193.8 | 202.9 | 189.4 | 337.4 | 337.5 | -11.2 | -26.5 | 196.0 | -25.9 |
| -75 | -90 | 22.1 | 482.7 | 473.4 | 481.8 | 338.1 | 342.7 | 0.4 | -11.8 | 483.8 | -11.3 |
| -75 | -85 | 27.5 | 481.9 | 474.2 | 495.8 | 350.9 | 354.7 | -28.6 | -31.5 | 489.9 | -31.1 |
| -75 | -75 | 24.4 | 456.8 | 444.2 | 472.3 | 354.8 | 334.9 | -19.3 | -5.7 | 448.1 | -5.0 |
| -75 | -60 | 34.5 | 460.4 | 461.1 | 477.0 | 326.6 | 315.5 | -15.1 | -21.7 | 441.7 | -21.2 |
| -75 | -45 | 37.6 | 479.2 | 480.5 | 500.4 | 345.8 | 331.4 | -20.1 | -12.5 | 454.7 | -11.9 |
| -75 | -30 | 37.4 | 480.9 | 466.1 | 472.4 | 333.1 | 337.6 | -21.3 | -13.3 | 469.5 | -12.8 |
| -75 | -15 | 35.9 | 403.7 | 334.7 | 369.9 | 334.3 | 264.2 | -20.2 | -13.5 | 433.3 | -13.3 |
| -75 | +0 | 38.8 | 344.3 | 270.4 | 234.5 | 239.9 | 139.9 | 386.8 | 627.4 | 402.0 | 626.4 |
| -75 | +15 | 36.8 | 334.9 | 258.2 | 209.0 | 193.0 | 105.1 | 229.9 | 489.4 | 407.5 | 488.5 |
| -75 | +30 | 34.5 | 170.6 | 175.8 | 186.6 | 336.2 | 322.7 | -32.1 | -18.4 | 165.5 | -17.8 |
| -75 | +45 | 39.9 | 189.0 | 183.2 | 192.1 | 336.8 | 329.3 | -11.6 | -0.9 | 178.2 | -0.5 |
| -75 | +60 | 28.8 | 179.5 | 190.6 | 203.0 | 361.0 | 342.8 | -13.1 | -32.6 | 178.9 | -32.3 |
| -75 | +75 | 32.1 | 184.7 | 179.6 | 191.7 | 334.6 | 316.3 | -6.8 | -12.2 | 162.7 | -12.0 |
| -75 | +85 | 28.6 | 207.0 | 188.4 | 194.9 | 348.9 | 339.3 | -26.2 | 5.5 | 201.0 | 6.4 |
| -75 | +90 | 26.9 | 208.7 | 192.3 | 182.9 | 345.6 | 332.3 | -27.5 | 0.7 | 193.5 | 1.1 |
| -60 | -90 | 25.2 | 496.1 | 486.1 | 487.6 | 342.8 | 326.9 | -12.1 | -8.4 | 485.5 | -7.9 |
| -60 | -85 | 38.2 | 474.4 | 484.0 | 479.2 | 331.0 | 316.4 | -27.2 | -30.4 | 484.8 | -29.7 |
| -60 | -75 | 32.5 | 478.8 | 462.5 | 477.4 | 330.2 | 321.3 | -19.7 | -19.2 | 474.0 | -18.6 |
| -60 | -60 | 34.8 | 480.1 | 473.0 | 483.1 | 347.1 | 329.4 | -17.8 | -20.5 | 459.2 | -20.0 |
| -60 | -45 | 44.8 | 469.8 | 433.4 | 479.5 | 335.6 | 326.1 | -8.4 | -29.7 | 458.7 | -29.2 |
| -60 | -30 | 36.0 | 465.0 | 469.7 | 477.3 | 321.3 | 328.6 | -11.8 | -9.2 | 459.4 | -8.8 |
| -60 | -15 | 44.5 | 411.2 | 328.3 | 380.7 | 336.8 | 276.5 | -6.3 | -15.3 | 456.9 | -14.6 |
| -60 | +0 | 34.8 | 335.4 | 256.4 | 216.8 | 263.5 | 165.4 | 242.3 | 491.3 | 411.6 | 490.3 |
| -60 | +15 | 44.8 | 203.0 | 189.8 | 198.1 | 342.1 | 289.1 | -28.7 | 7.4 | 176.8 | 7.9 |
| -60 | +30 | 33.2 | 191.8 | 178.3 | 192.8 | 336.4 | 315.3 | -17.2 | -23.4 | 184.1 | -23.0 |
| -60 | +45 | 31.8 | 180.1 | 182.7 | 191.0 | 341.1 | 333.7 | -11.2 | -26.1 | 169.5 | -25.8 |
| -60 | +60 | 36.6 | 188.1 | 176.0 | 195.1 | 346.0 | 328.7 | -10.4 | -32.8 | 190.6 | -32.1 |
| -60 | +75 | 27.8 | 186.5 | 184.2 | 195.8 | 344.8 | 322.1 | -30.5 | -15.6 | 185.7 | -15.1 |
| -60 | +85 | 32.5 | 205.1 | 196.7 | 196.5 | 344.5 | 353.6 | -18.3 | -6.2 | 211.1 | -5.8 |
| -60 | +90 | 24.1 | 206.4 | 205.1 | 208.1 | 343.8 | 346.4 | -18.0 | 6.6 | 190.5 | 7.1 |
| -45 | -90 | 31.4 | 495.8 | 494.3 | 509.0 | 350.4 | 341.5 | -21.0 | -27.7 | 493.6 | -27.1 |
| -45 | -85 | 27.1 | 497.3 | 485.7 | 497.4 | 344.0 | 336.1 | -25.1 | -11.5 | 498.9 | -10.7 |
| -45 | -75 | 23.2 | 453.4 | 470.7 | 466.1 | 345.4 | 327.9 | -16.6 | -13.5 | 474.4 | -12.4 |
| -45 | -60 | 48.9 | 475.0 | 472.1 | 477.4 | 339.8 | 305.8 | -24.4 | -13.2 | 455.5 | -12.8 |
| -45 | -45 | 22.3 | 462.1 | 462.0 | 487.1 | 353.9 | 340.9 | -5.9 | -12.5 | 461.2 | -11.9 |
| -45 | -30 | 32.6 | 456.2 | 463.4 | 487.8 | 344.8 | 328.5 | -30.2 | -19.2 | 450.8 | -19.0 |
| -45 | -15 | 31.3 | 496.1 | 410.9 | 419.4 | 329.7 | 292.2 | -13.1 | -18.2 | 458.8 | -17.9 |
| -45 | +0 | 41.6 | 349.4 | 244.7 | 213.0 | 236.3 | 152.8 | 323.1 | 580.1 | 448.4 | 579.3 |
| -45 | +15 | 33.9 | 206.7 | 187.0 | 173.3 | 332.9 | 280.2 | -28.8 | -9.5 | 180.7 | -8.8 |
| -45 | +30 | 33.4 | 163.5 | 181.2 | 200.2 | 323.0 | 308.7 | -3.0 | -35.2 | 152.1 | -34.6 |
| -45 | +45 | 32.2 | 174.7 | 159.9 | 194.2 | 342.7 | 319.8 | -6.2 | -29.7 | 153.9 | -29.2 |
| -45 | +60 | 20.7 | 174.1 | 174.8 | 187.4 | 341.6 | 324.7 | -22.7 | -35.1 | 171.0 | -34.6 |
| -45 | +75 | 28.2 | 176.2 | 187.1 | 186.5 | 335.9 | 318.4 | -27.4 | -24.1 | 186.7 | -23.7 |
| -45 | +85 | 23.9 | 190.8 | 195.8 | 197.9 | 335.6 | 344.0 | -31.9 | -21.7 | 186.0 | -21.3 |
| -45 | +90 | 35.1 | 207.7 | 202.4 | 196.4 | 344.5 | 335.5 | -30.9 | -29.2 | 197.3 | -28.6 |
| -30 | -90 | 20.3 | 489.2 | 480.9 | 488.0 | 348.3 | 331.3 | -6.6 | -4.0 | 473.1 | -2.9 |
| -30 | -85 | 22.1 | 486.1 | 484.8 | 486.6 | 333.9 | 339.4 | -30.9 | -9.5 | 484.3 | -9.3 |
| -30 | -75 | 17.6 | 487.3 | 481.6 | 474.7 | 332.1 | 324.2 | -29.4 | -24.2 | 479.0 | -23.7 |
| -30 | -60 | 34.5 | 469.7 | 465.3 | 475.5 | 332.6 | 314.0 | -27.2 | -16.1 | 462.9 | -15.6 |
| -30 | -45 | 34.1 | 484.7 | 468.2 | 494.0 | 341.8 | 339.3 | -5.3 | -5.5 | 442.7 | -5.3 |
| -30 | -30 | 33.3 | 288.9 | 418.2 | 461.6 | 338.0 | 326.3 | -17.3 | -21.9 | 181.6 | -21.3 |
| -30 | -15 | 25.7 | 561.1 | 451.8 | 421.2 | 355.9 | 275.3 | 264.8 | 481.4 | 641.3 | 480.4 |
| -30 | +0 | 27.9 | 400.9 | 276.1 | 235.7 | 281.8 | 198.6 | 349.8 | 600.5 | 500.0 | 599.5 |
| -30 | +15 | 33.4 | 194.8 | 192.7 | 178.3 | 332.4 | 291.8 | -17.4 | -3.9 | 190.2 | -3.3 |
| -30 | +30 | 31.5 | 184.1 | 193.0 | 184.7 | 337.0 | 313.7 | 0.1 | 0.9 | 190.5 | 1.3 |
| -30 | +45 | 31.0 | 187.8 | 186.0 | 190.3 | 342.3 | 337.8 | 2.9 | -13.3 | 193.1 | -12.4 |
| -30 | +60 | 33.4 | 188.0 | 185.6 | 198.0 | 349.3 | 334.9 | -8.1 | -23.3 | 185.4 | -22.5 |
| -30 | +75 | 32.2 | 182.8 | 180.3 | 191.2 | 334.2 | 320.1 | -21.3 | -19.1 | 192.5 | -18.8 |
| -30 | +85 | 14.7 | 194.7 | 196.4 | 186.4 | 339.5 | 333.3 | -20.6 | -18.0 | 198.9 | -17.5 |
| -30 | +90 | 25.1 | 190.1 | 184.9 | 198.4 | 346.5 | 335.1 | -32.2 | -10.3 | 187.3 | -9.8 |
| -15 | -90 | 17.7 | 501.0 | 476.1 | 488.8 | 359.9 | 339.6 | -19.2 | -0.7 | 491.1 | -0.2 |
| -15 | -85 | 28.2 | 476.8 | 478.8 | 489.1 | 349.2 | 339.6 | -30.8 | -6.4 | 479.7 | -5.9 |
| -15 | -75 | 31.2 | 488.5 | 481.9 | 482.3 | 331.8 | 326.2 | -35.0 | -19.2 | 483.5 | -19.0 |
| -15 | -60 | 31.6 | 487.6 | 481.9 | 483.1 | 325.6 | 326.9 | -36.4 | -27.6 | 465.6 | -26.7 |
| -15 | -45 | 37.6 | 299.7 | 425.9 | 465.6 | 334.1 | 295.7 | -35.0 | -25.2 | 194.1 | -25.3 |
| -15 | -30 | 44.0 | 287.8 | 415.2 | 443.3 | 326.7 | 299.2 | -8.4 | -5.6 | 184.7 | -5.3 |
| -15 | -15 | 35.0 | 479.4 | 450.7 | 439.6 | 302.1 | 279.8 | -28.9 | -13.8 | 418.5 | -13.3 |
| -15 | +0 | 27.4 | 416.2 | 284.2 | 234.5 | 244.5 | 162.8 | 319.3 | 580.6 | 520.7 | 579.6 |
| -15 | +15 | 32.2 | 193.8 | 186.9 | 168.6 | 320.8 | 294.7 | -22.6 | -15.9 | 187.8 | -15.2 |
| -15 | +30 | 32.5 | 204.1 | 183.1 | 198.2 | 332.6 | 320.5 | -15.2 | -18.5 | 188.2 | -18.0 |
| -15 | +45 | 35.0 | 191.5 | 191.5 | 177.5 | 321.0 | 313.2 | -6.0 | -21.6 | 185.6 | -21.5 |
| -15 | +60 | 29.0 | 202.1 | 178.2 | 176.0 | 334.7 | 309.1 | -3.1 | -11.3 | 193.0 | -11.2 |
| -15 | +75 | 28.6 | 194.3 | 181.1 | 189.0 | 338.4 | 338.2 | -15.2 | -26.5 | 191.6 | -26.0 |
| -15 | +85 | 19.6 | 194.7 | 193.0 | 199.8 | 340.4 | 344.2 | 0.8 | -16.1 | 194.9 | -15.5 |
| -15 | +90 | 27.3 | 196.7 | 182.7 | 197.3 | 345.5 | 354.1 | -20.4 | -22.9 | 197.7 | -22.7 |
| +0 | -90 | 17.2 | 498.7 | 489.8 | 499.0 | 355.8 | 348.0 | -15.4 | 0.4 | 494.0 | 0.7 |
| +0 | -85 | 29.0 | 484.8 | 483.5 | 485.0 | 338.0 | 341.8 | -8.4 | -15.3 | 484.1 | -14.9 |
| +0 | -75 | 30.5 | 479.5 | 484.4 | 484.3 | 337.1 | 337.3 | -19.5 | -12.9 | 484.1 | -12.8 |
| +0 | -60 | 25.2 | 486.8 | 491.2 | 477.7 | 322.8 | 313.5 | -26.8 | -30.7 | 467.4 | -29.8 |
| +0 | -45 | 38.6 | 481.9 | 478.5 | 468.6 | 323.1 | 301.8 | -30.7 | -28.6 | 458.5 | -28.1 |
| +0 | -30 | 39.1 | 282.1 | 410.7 | 458.7 | 326.3 | 314.9 | -13.1 | -25.1 | 173.4 | -24.7 |
| +0 | -15 | 36.8 | 295.7 | 423.6 | 454.0 | 314.3 | 300.6 | -2.6 | -17.8 | 185.8 | -17.2 |
| +0 | +0 | 27.0 | 424.1 | 295.0 | 246.6 | 260.4 | 189.2 | 281.3 | 537.9 | 526.5 | 537.0 |
| +0 | +15 | 31.6 | 204.8 | 185.9 | 173.3 | 329.3 | 304.0 | -9.7 | -9.9 | 187.6 | -9.5 |
| +0 | +30 | 33.1 | 210.6 | 191.8 | 176.5 | 318.1 | 313.4 | -20.6 | -26.9 | 182.5 | -26.3 |
| +0 | +45 | 30.3 | 196.8 | 186.6 | 189.3 | 324.6 | 319.7 | -30.1 | -24.4 | 173.8 | -24.1 |
| +0 | +60 | 27.2 | 193.1 | 198.6 | 190.8 | 332.4 | 322.7 | -7.3 | -27.5 | 188.9 | -26.9 |
| +0 | +75 | 31.0 | 188.9 | 190.7 | 196.3 | 337.6 | 329.1 | -24.4 | -30.6 | 186.1 | -30.1 |
| +0 | +85 | 29.3 | 197.7 | 199.7 | 203.0 | 348.0 | 340.6 | -5.6 | -25.0 | 193.0 | -24.2 |
| +0 | +90 | 20.0 | 201.9 | 192.2 | 193.4 | 342.7 | 339.1 | -11.9 | 2.3 | 201.8 | 2.7 |
| +15 | -90 | 24.3 | 484.9 | 481.6 | 492.9 | 353.7 | 351.9 | -28.7 | -1.5 | 495.3 | -1.1 |
| +15 | -85 | 34.6 | 479.8 | 470.0 | 491.1 | 342.7 | 339.2 | -17.9 | -17.9 | 491.1 | -17.2 |
| +15 | -75 | 23.4 | 478.0 | 469.7 | 476.4 | 331.1 | 309.7 | -17.6 | -22.7 | 479.9 | -22.2 |
| +15 | -60 | 32.5 | 481.3 | 486.5 | 483.2 | 342.6 | 331.1 | -10.5 | -8.3 | 466.9 | -7.9 |
| +15 | -45 | 41.7 | 285.3 | 414.7 | 456.0 | 337.2 | 322.3 | -31.1 | 1.4 | 177.3 | 1.9 |
| +15 | -30 | 29.7 | 289.8 | 415.4 | 448.9 | 323.9 | 299.4 | -22.7 | -23.2 | 185.8 | -22.9 |
| +15 | -15 | 35.9 | 486.9 | 470.2 | 432.1 | 302.7 | 264.5 | -23.4 | -17.5 | 459.3 | -17.2 |
| +15 | +0 | 28.6 | 392.4 | 262.8 | 202.6 | 218.0 | 124.5 | 298.2 | 555.7 | 492.5 | 554.8 |
| +15 | +15 | 33.1 | 197.7 | 190.9 | 185.2 | 328.0 | 288.9 | -27.3 | -28.8 | 183.6 | -28.3 |
| +15 | +30 | 48.1 | 197.9 | 187.9 | 190.2 | 327.1 | 291.5 | -14.7 | -11.1 | 182.0 | -10.7 |
| +15 | +45 | 48.0 | 183.1 | 176.2 | 189.8 | 333.8 | 301.3 | -11.4 | -30.1 | 192.6 | -29.3 |
| +15 | +60 | 24.0 | 199.1 | 192.9 | 192.8 | 351.0 | 325.3 | -16.9 | -9.4 | 201.7 | -8.8 |
| +15 | +75 | 22.2 | 199.0 | 176.9 | 188.1 | 331.2 | 330.5 | -15.2 | -2.7 | 197.7 | -2.4 |
| +15 | +85 | 30.2 | 178.0 | 191.6 | 195.6 | 350.3 | 345.1 | -13.0 | -17.0 | 189.3 | -16.9 |
| +15 | +90 | 27.3 | 195.7 | 192.3 | 188.3 | 333.9 | 352.1 | -32.0 | -5.1 | 209.2 | -4.3 |
| +30 | -90 | 21.3 | 482.1 | 486.4 | 488.0 | 341.1 | 329.3 | -15.7 | -24.4 | 492.7 | -24.0 |
| +30 | -85 | 28.3 | 476.1 | 491.1 | 488.3 | 349.3 | 338.8 | -23.9 | -25.8 | 493.8 | -25.2 |
| +30 | -75 | 31.0 | 476.5 | 472.6 | 484.9 | 335.9 | 342.2 | -30.2 | -20.0 | 472.7 | -19.4 |
| +30 | -60 | 29.3 | 470.7 | 480.0 | 487.2 | 335.6 | 321.4 | -18.1 | -7.5 | 473.8 | -6.8 |
| +30 | -45 | 28.5 | 461.9 | 466.7 | 481.6 | 330.0 | 332.8 | -24.1 | -25.5 | 473.1 | -25.2 |
| +30 | -30 | 33.5 | 282.3 | 411.4 | 455.7 | 338.6 | 300.0 | -12.7 | -14.5 | 173.1 | -14.0 |
| +30 | -15 | 36.9 | 281.8 | 410.2 | 414.5 | 337.2 | 269.0 | -19.3 | -28.7 | 176.3 | -28.0 |
| +30 | +0 | 25.3 | 400.6 | 284.3 | 267.3 | 283.0 | 202.7 | 352.2 | 593.4 | 502.3 | 592.4 |
| +30 | +15 | 32.1 | 196.8 | 181.4 | 172.4 | 318.1 | 266.0 | -30.6 | -28.8 | 181.9 | -28.7 |
| +30 | +30 | 32.5 | 209.4 | 190.8 | 181.8 | 325.8 | 294.8 | -14.4 | -23.2 | 177.0 | -22.8 |
| +30 | +45 | 29.1 | 195.3 | 190.4 | 200.9 | 345.6 | 341.5 | -29.0 | -34.5 | 197.2 | -33.7 |
| +30 | +60 | 33.7 | 199.2 | 172.9 | 203.8 | 340.9 | 329.4 | -14.8 | -23.5 | 195.8 | -23.3 |
| +30 | +75 | 24.4 | 187.2 | 182.6 | 183.9 | 335.2 | 322.6 | -33.6 | -9.1 | 194.0 | -8.5 |
| +30 | +85 | 23.9 | 196.3 | 204.6 | 200.5 | 350.9 | 336.8 | -23.5 | -10.1 | 199.2 | -9.6 |
| +30 | +90 | 23.2 | 205.8 | 197.1 | 198.0 | 344.6 | 350.0 | 7.1 | -8.4 | 200.2 | -8.2 |
| +45 | -90 | 27.8 | 481.4 | 482.1 | 493.9 | 346.3 | 345.5 | -21.5 | -10.7 | 478.7 | -10.2 |
| +45 | -85 | 40.8 | 483.0 | 483.3 | 479.8 | 344.9 | 334.7 | -0.1 | -25.0 | 488.1 | -24.6 |
| +45 | -75 | 29.8 | 462.9 | 470.1 | 479.2 | 332.7 | 334.5 | -23.0 | -22.1 | 463.4 | -21.8 |
| +45 | -60 | 27.5 | 289.7 | 415.7 | 439.6 | 343.1 | 338.5 | -8.0 | -25.5 | 183.8 | -25.3 |
| +45 | -45 | 32.1 | 452.7 | 446.8 | 478.6 | 331.7 | 316.5 | -30.2 | -28.8 | 455.7 | -28.4 |
| +45 | -30 | 35.2 | 473.5 | 477.8 | 470.5 | 336.1 | 327.4 | -28.0 | -21.4 | 460.4 | -20.9 |
| +45 | -15 | 34.4 | 486.7 | 396.9 | 396.3 | 332.5 | 266.3 | -29.0 | -36.1 | 457.7 | -35.5 |
| +45 | +0 | 36.9 | 305.1 | 220.2 | 260.6 | 240.9 | 163.0 | 246.0 | 494.9 | 370.2 | 493.9 |
| +45 | +15 | 37.2 | 342.7 | 267.3 | 257.5 | 335.7 | 239.7 | 174.0 | 347.3 | 435.8 | 348.2 |
| +45 | +30 | 35.0 | 194.0 | 173.7 | 195.4 | 348.0 | 313.1 | -24.9 | -16.3 | 184.1 | -15.4 |
| +45 | +45 | 29.6 | 187.1 | 196.9 | 188.9 | 339.1 | 350.5 | -9.0 | -19.8 | 181.8 | -19.8 |
| +45 | +60 | 35.0 | 162.8 | 180.5 | 186.8 | 338.6 | 330.6 | 3.8 | -21.0 | 179.9 | -20.6 |
| +45 | +75 | 33.9 | 181.5 | 187.2 | 183.8 | 338.0 | 332.6 | -24.9 | -21.7 | 182.0 | -21.3 |
| +45 | +85 | 26.1 | 194.7 | 187.7 | 196.4 | 347.2 | 340.5 | -32.7 | -18.9 | 186.9 | -17.9 |
| +45 | +90 | 10.9 | 197.1 | 197.9 | 193.2 | 335.1 | 341.2 | -10.6 | -23.3 | 204.5 | -22.8 |
| +60 | -90 | 20.4 | 481.7 | 488.3 | 486.9 | 342.6 | 328.0 | -28.8 | -11.7 | 506.7 | -11.4 |
| +60 | -85 | 22.5 | 481.6 | 466.0 | 492.4 | 346.7 | 327.1 | -19.4 | -3.2 | 485.7 | -2.7 |
| +60 | -75 | 26.6 | 455.9 | 472.3 | 485.3 | 348.2 | 332.8 | -20.0 | -27.6 | 469.4 | -27.0 |
| +60 | -60 | 38.7 | 461.9 | 474.7 | 484.1 | 338.8 | 320.9 | -15.5 | -9.9 | 451.3 | -9.6 |
| +60 | -45 | 29.8 | 460.5 | 457.8 | 478.3 | 336.4 | 326.1 | -6.6 | -17.6 | 452.0 | -17.0 |
| +60 | -30 | 33.7 | 459.5 | 446.4 | 475.6 | 339.1 | 319.1 | -31.9 | -23.6 | 475.1 | -23.2 |
| +60 | -15 | 37.4 | 457.4 | 369.7 | 412.0 | 338.1 | 278.8 | -22.1 | -1.1 | 440.4 | -0.5 |
| +60 | +0 | 39.0 | 303.5 | 235.0 | 197.0 | 185.8 | 115.8 | 237.1 | 493.8 | 357.4 | 492.9 |
| +60 | +15 | 39.7 | 208.8 | 185.1 | 188.3 | 325.3 | 276.3 | -31.6 | -7.3 | 173.0 | -7.1 |
| +60 | +30 | 37.7 | 186.5 | 152.9 | 198.4 | 347.3 | 320.2 | -6.6 | 24.0 | 157.0 | 24.5 |
| +60 | +45 | 33.4 | 174.1 | 186.2 | 186.7 | 337.0 | 334.4 | -17.1 | -25.3 | 189.6 | -24.8 |
| +60 | +60 | 39.8 | 191.0 | 185.3 | 182.8 | 340.2 | 323.8 | -14.7 | -28.2 | 181.1 | -27.9 |
| +60 | +75 | 25.9 | 178.5 | 189.4 | 196.0 | 344.8 | 338.2 | -14.6 | -31.7 | 178.7 | -31.2 |
| +60 | +85 | 21.0 | 184.1 | 187.6 | 192.5 | 345.6 | 323.2 | -26.6 | -32.7 | 192.4 | -32.4 |
| +60 | +90 | 17.0 | 193.9 | 198.1 | 195.4 | 339.4 | 341.3 | -27.1 | -33.2 | 190.1 | -32.5 |
| +75 | -90 | 21.4 | 484.5 | 476.0 | 480.8 | 340.8 | 319.9 | -11.2 | -19.5 | 488.2 | -18.9 |
| +75 | -85 | 32.0 | 470.5 | 494.0 | 496.9 | 344.0 | 343.5 | -18.1 | -29.3 | 474.4 | -28.7 |
| +75 | -75 | 33.9 | 451.6 | 457.8 | 480.1 | 335.6 | 340.8 | -11.4 | -18.0 | 461.1 | -17.5 |
| +75 | -60 | 36.1 | 464.0 | 487.9 | 497.4 | 336.0 | 330.7 | -21.3 | -8.6 | 452.5 | -8.1 |
| +75 | -45 | 38.2 | 460.9 | 447.5 | 482.3 | 342.3 | 323.5 | -14.3 | -24.6 | 472.5 | -23.9 |
| +75 | -30 | 44.9 | 453.9 | 447.9 | 463.6 | 333.6 | 315.9 | -24.5 | -26.3 | 455.9 | -25.9 |
| +75 | -15 | 36.4 | 378.9 | 275.8 | 234.7 | 271.2 | 188.3 | 150.7 | 365.7 | 456.7 | 366.6 |
| +75 | +0 | 34.7 | 291.9 | 206.6 | 241.1 | 266.5 | 161.4 | 396.1 | 663.1 | 345.0 | 662.1 |
| +75 | +15 | 37.0 | 198.3 | 195.2 | 196.0 | 343.2 | 320.0 | -9.4 | -33.5 | 184.1 | -32.9 |
| +75 | +30 | 45.6 | 183.3 | 165.4 | 184.1 | 338.1 | 336.9 | -18.3 | -32.5 | 184.8 | -32.2 |
| +75 | +45 | 40.2 | 194.8 | 193.5 | 177.5 | 327.3 | 317.1 | -10.8 | -10.2 | 183.3 | -9.6 |
| +75 | +60 | 40.7 | 170.1 | 184.7 | 190.3 | 341.8 | 324.9 | -15.6 | -30.0 | 188.4 | -29.5 |
| +75 | +75 | 28.8 | 183.8 | 186.6 | 192.4 | 344.2 | 331.6 | -32.4 | -13.5 | 182.1 | -12.9 |
| +75 | +85 | 26.6 | 202.4 | 197.1 | 208.0 | 355.9 | 351.6 | -15.7 | -24.3 | 207.7 | -23.6 |
| +75 | +90 | 26.8 | 196.9 | 186.2 | 174.6 | 331.6 | 322.9 | -26.8 | -15.2 | 205.6 | -14.8 |
| +85 | -90 | 31.0 | 475.1 | 469.2 | 479.9 | 338.5 | 339.8 | -27.0 | -11.4 | 474.0 | -11.1 |
| +85 | -85 | 26.9 | 480.8 | 479.3 | 491.3 | 338.5 | 346.2 | -8.4 | -27.5 | 478.4 | -27.1 |
| +85 | -75 | 27.5 | 479.1 | 468.9 | 493.5 | 340.1 | 344.0 | -16.5 | -33.4 | 458.1 | -32.8 |
| +85 | -60 | 33.4 | 458.5 | 477.3 | 493.4 | 333.7 | 340.9 | -15.4 | -31.0 | 451.3 | -30.8 |
| +85 | -45 | 27.0 | 469.2 | 471.5 | 479.8 | 335.2 | 328.5 | -23.1 | -25.5 | 444.0 | -24.7 |
| +85 | -30 | 42.7 | 486.9 | 466.9 | 459.5 | 324.2 | 306.2 | -4.8 | -27.8 | 442.1 | -27.1 |
| +85 | -15 | 34.3 | 301.0 | 430.4 | 452.1 | 457.4 | 453.1 | 422.4 | 166.0 | 194.4 | 165.7 |
| +85 | +0 | 40.4 | 289.6 | 417.8 | 467.8 | 463.9 | 465.7 | 408.0 | 151.5 | 183.6 | 151.3 |
| +85 | +15 | 40.6 | 281.0 | 411.3 | 449.1 | 462.7 | 461.1 | 395.1 | 136.7 | 174.7 | 136.3 |
| +85 | +30 | 42.4 | 184.0 | 188.6 | 196.8 | 356.4 | 322.7 | -31.0 | -16.7 | 186.4 | -16.0 |
| +85 | +45 | 33.4 | 188.4 | 177.7 | 187.9 | 338.4 | 333.7 | -26.7 | -13.5 | 180.8 | -13.1 |
| +85 | +60 | 49.4 | 183.7 | 162.6 | 191.4 | 331.9 | 323.9 | -24.9 | -28.2 | 165.1 | -27.8 |
| +85 | +75 | 29.9 | 181.1 | 166.5 | 211.9 | 356.7 | 346.5 | -6.9 | -16.0 | 175.6 | -15.5 |
| +85 | +85 | 24.2 | 184.3 | 195.2 | 191.1 | 340.3 | 337.9 | -11.0 | -17.8 | 188.5 | -17.1 |
| +85 | +90 | 40.8 | 195.0 | 194.6 | 192.4 | 342.5 | 354.1 | -22.0 | -15.5 | 204.2 | -15.0 |
| +90 | -90 | 25.7 | 503.3 | 504.8 | 492.9 | 348.2 | 346.0 | -25.1 | 0.0 | 490.5 | 0.7 |
| +90 | -85 | 26.1 | 489.2 | 469.2 | 490.8 | 345.9 | 351.9 | -6.8 | -14.1 | 477.2 | -13.5 |
| +90 | -75 | 41.4 | 456.9 | 458.2 | 472.4 | 338.3 | 326.3 | -26.5 | -22.3 | 469.5 | -21.8 |
| +90 | -60 | 49.8 | 467.0 | 474.9 | 475.8 | 330.5 | 326.6 | -27.6 | -20.6 | 444.2 | -19.7 |
| +90 | -45 | 38.6 | 489.3 | 472.2 | 463.2 | 322.9 | 311.6 | -15.6 | -13.8 | 442.5 | -13.3 |
| +90 | -30 | 31.8 | 477.7 | 482.7 | 471.6 | 331.8 | 307.4 | -23.3 | -18.5 | 438.9 | -18.1 |
| +90 | -15 | 28.8 | 290.0 | 418.7 | 459.7 | 463.1 | 453.2 | 402.8 | 150.6 | 182.9 | 150.6 |
| +90 | +0 | 38.0 | 291.7 | 421.2 | 459.8 | 465.2 | 466.8 | 422.5 | 167.1 | 185.4 | 166.9 |
| +90 | +15 | 40.3 | 292.3 | 421.5 | 476.2 | 474.8 | 471.6 | 421.8 | 164.8 | 187.2 | 164.4 |
| +90 | +30 | 38.2 | 295.1 | 424.1 | 473.0 | 472.9 | 459.2 | 370.3 | 127.3 | 190.8 | 127.3 |
| +90 | +45 | 34.6 | 174.1 | 190.1 | 192.7 | 346.3 | 342.7 | -19.6 | -9.4 | 163.3 | -8.8 |
| +90 | +60 | 34.7 | 182.4 | 168.6 | 206.2 | 334.7 | 340.2 | -14.5 | -8.3 | 166.7 | -8.1 |
| +90 | +75 | 29.4 | 168.7 | 182.3 | 189.2 | 337.6 | 339.1 | -22.0 | -30.3 | 179.1 | -29.9 |
| +90 | +85 | 20.9 | 195.5 | 193.0 | 187.9 | 340.6 | 331.4 | -15.1 | 7.5 | 186.8 | 8.0 |
| +90 | +90 | 26.3 | 212.1 | 190.5 | 203.6 | 352.0 | 342.4 | -20.6 | -19.8 | 191.2 | -19.1 |

### b / per cell: min LEGS (mm, worse side; nominal cameras)

| roll | pitch | relief max | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| -90 | -90 | 34.9 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -90 | -85 | 24.9 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -90 | -75 | 27.7 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -90 | -60 | 31.4 | 100.8 | 100.8 | 125.2 | 97.1 | 20.0 | >=150 | >=150 | 99.7 | >=150 |
| -90 | -45 | 40.2 | 80.4 | 80.4 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.4 | >=150 |
| -90 | -30 | 37.7 | 80.4 | 80.4 | 108.3 | 29.2 | 0.0 | >=150 | >=150 | 77.5 | >=150 |
| -90 | -15 | 35.0 | 80.1 | 80.1 | 114.8 | 49.2 | 0.1 | >=150 | >=150 | 77.1 | >=150 |
| -90 | +0 | 39.0 | 80.2 | 80.2 | 80.0 | 66.7 | 4.1 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +15 | 38.0 | 80.2 | 80.2 | 94.6 | 32.3 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +30 | 32.3 | 80.2 | 80.2 | 123.1 | 92.5 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +45 | 36.3 | 80.2 | 80.2 | 123.1 | 97.1 | 19.8 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +60 | 34.7 | 80.2 | 80.2 | 123.1 | 84.0 | 15.7 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +75 | 29.1 | 80.3 | 80.3 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.3 | >=150 |
| -90 | +85 | 19.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -90 | +90 | 25.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -85 | -90 | 22.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| -85 | -85 | 36.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -85 | -75 | 32.7 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -85 | -60 | 38.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| -85 | -45 | 41.3 | 100.8 | 100.8 | 117.5 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| -85 | -30 | 32.9 | 100.8 | 100.8 | 58.3 | 30.9 | 0.0 | >=150 | >=150 | 99.7 | >=150 |
| -85 | -15 | 36.1 | 80.2 | 80.2 | 70.4 | 39.0 | 0.1 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +0 | 38.8 | 80.2 | 80.2 | 29.2 | 20.2 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +15 | 33.6 | 80.2 | 80.2 | 38.6 | 21.5 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +30 | 39.0 | 80.2 | 80.2 | 123.1 | 50.4 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +45 | 42.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +60 | 39.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +75 | 33.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +85 | 22.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -85 | +90 | 22.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -75 | -90 | 22.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -75 | -85 | 27.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -75 | -75 | 24.4 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| -75 | -60 | 34.5 | 100.8 | 100.8 | 125.2 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| -75 | -45 | 37.6 | 100.6 | 100.6 | 124.7 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| -75 | -30 | 37.4 | 99.7 | 99.7 | 78.4 | 50.5 | 0.1 | >=150 | >=150 | 99.6 | >=150 |
| -75 | -15 | 35.9 | 80.2 | 80.2 | 74.5 | 46.5 | 10.7 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +0 | 38.8 | 80.2 | 80.2 | 98.9 | 65.9 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +15 | 36.8 | 80.2 | 80.2 | 59.4 | 82.4 | 13.5 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +30 | 34.5 | 80.2 | 80.2 | 92.1 | 33.2 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +45 | 39.9 | 79.7 | 79.7 | 123.0 | 97.0 | 20.0 | >=150 | >=150 | 76.6 | >=150 |
| -75 | +60 | 28.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +75 | 32.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| -75 | +85 | 28.6 | 81.6 | 81.6 | 123.2 | 97.3 | 20.9 | >=150 | >=150 | 78.7 | >=150 |
| -75 | +90 | 26.9 | 81.9 | 81.9 | 123.2 | 97.3 | 20.9 | >=150 | >=150 | 79.2 | >=150 |
| -60 | -90 | 25.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| -60 | -85 | 38.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| -60 | -75 | 32.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| -60 | -60 | 34.8 | 95.3 | 95.3 | 124.1 | 97.1 | 20.0 | >=150 | >=150 | 94.5 | >=150 |
| -60 | -45 | 44.8 | 89.5 | 89.5 | 118.9 | 97.1 | 19.7 | >=150 | >=150 | 87.7 | >=150 |
| -60 | -30 | 36.0 | 96.0 | 96.0 | 88.9 | 83.0 | 13.9 | >=150 | >=150 | 95.3 | >=150 |
| -60 | -15 | 44.5 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +0 | 34.8 | 85.3 | 85.3 | 99.4 | 97.9 | 21.2 | >=150 | >=150 | 83.0 | >=150 |
| -60 | +15 | 44.8 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +30 | 33.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +45 | 31.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +60 | 36.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +75 | 27.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +85 | 32.5 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -60 | +90 | 24.1 | 84.2 | 84.2 | 123.3 | 97.7 | 21.2 | >=150 | >=150 | 81.7 | >=150 |
| -45 | -90 | 31.4 | 100.8 | 100.8 | 125.2 | 97.2 | 20.8 | >=150 | >=150 | 99.7 | >=150 |
| -45 | -85 | 27.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -45 | -75 | 23.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -45 | -60 | 48.9 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| -45 | -45 | 22.3 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| -45 | -30 | 32.6 | 94.3 | 94.3 | 124.0 | 97.1 | 20.5 | >=150 | >=150 | 93.3 | >=150 |
| -45 | -15 | 31.3 | 97.0 | 97.0 | 124.3 | 97.1 | 20.5 | >=150 | >=150 | 96.5 | >=150 |
| -45 | +0 | 41.6 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +15 | 33.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +30 | 33.4 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +45 | 32.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +60 | 20.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +75 | 28.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +85 | 23.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -45 | +90 | 35.1 | 80.8 | 80.8 | 123.1 | 97.2 | 20.8 | >=150 | >=150 | 77.9 | >=150 |
| -30 | -90 | 20.3 | 100.8 | 100.8 | 125.2 | 97.2 | 20.8 | >=150 | >=150 | 99.7 | >=150 |
| -30 | -85 | 22.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -30 | -75 | 17.6 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -30 | -60 | 34.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| -30 | -45 | 34.1 | 81.1 | 81.1 | 94.6 | 68.6 | 5.8 | >=150 | >=150 | 78.2 | >=150 |
| -30 | -30 | 33.3 | 92.6 | 92.6 | 123.9 | 97.1 | 20.5 | >=150 | >=150 | 91.3 | >=150 |
| -30 | -15 | 25.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +0 | 27.9 | 98.2 | 98.2 | 124.4 | 100.2 | 23.4 | >=150 | >=150 | 97.9 | >=150 |
| -30 | +15 | 33.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +30 | 31.5 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +45 | 31.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +60 | 33.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +75 | 32.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +85 | 14.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -30 | +90 | 25.1 | 80.6 | 80.6 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.6 | >=150 |
| -15 | -90 | 17.7 | 100.8 | 100.8 | 125.2 | 97.2 | 20.8 | >=150 | >=150 | 99.7 | >=150 |
| -15 | -85 | 28.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| -15 | -75 | 31.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| -15 | -60 | 31.6 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| -15 | -45 | 37.6 | 94.6 | 94.6 | 124.1 | 97.1 | 20.5 | >=150 | >=150 | 93.7 | >=150 |
| -15 | -30 | 44.0 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| -15 | -15 | 35.0 | 93.9 | 93.9 | 124.0 | 97.1 | 19.7 | >=150 | >=150 | 92.9 | >=150 |
| -15 | +0 | 27.4 | 86.9 | 86.9 | 123.5 | 98.1 | 20.6 | >=150 | >=150 | 84.8 | >=150 |
| -15 | +15 | 32.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +30 | 32.5 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +45 | 35.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +60 | 29.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +75 | 28.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +85 | 19.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| -15 | +90 | 27.3 | 81.6 | 81.6 | 123.2 | 97.3 | 20.8 | >=150 | >=150 | 78.8 | >=150 |
| +0 | -90 | 17.2 | 100.8 | 100.8 | 125.2 | 97.2 | 20.8 | >=150 | >=150 | 99.7 | >=150 |
| +0 | -85 | 29.0 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +0 | -75 | 30.5 | 100.8 | 100.8 | 125.2 | 97.2 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +0 | -60 | 25.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.0 | >=150 | >=150 | 99.7 | >=150 |
| +0 | -45 | 38.6 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| +0 | -30 | 39.1 | 92.9 | 92.9 | 123.9 | 97.1 | 20.5 | >=150 | >=150 | 91.7 | >=150 |
| +0 | -15 | 36.8 | 83.9 | 83.9 | 123.3 | 97.1 | 20.5 | >=150 | >=150 | 81.4 | >=150 |
| +0 | +0 | 27.0 | 100.8 | 100.8 | 125.2 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| +0 | +15 | 31.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +30 | 33.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +45 | 30.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +60 | 27.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +75 | 31.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +85 | 29.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +0 | +90 | 20.0 | 86.8 | 86.8 | 123.5 | 98.1 | 21.5 | >=150 | >=150 | 84.7 | >=150 |
| +15 | -90 | 24.3 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +15 | -85 | 34.6 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +15 | -75 | 23.4 | 100.8 | 100.8 | 125.2 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| +15 | -60 | 32.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +15 | -45 | 41.7 | 91.9 | 91.9 | 123.8 | 97.1 | 20.6 | >=150 | >=150 | 90.6 | >=150 |
| +15 | -30 | 29.7 | 94.8 | 94.8 | 124.1 | 97.1 | 20.6 | >=150 | >=150 | 93.9 | >=150 |
| +15 | -15 | 35.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +0 | 28.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +15 | 33.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.3 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +30 | 48.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +45 | 48.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +60 | 24.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +75 | 22.2 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +85 | 30.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| +15 | +90 | 27.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| +30 | -90 | 21.3 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +30 | -85 | 28.3 | 100.8 | 100.8 | 125.2 | 97.2 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +30 | -75 | 31.0 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +30 | -60 | 29.3 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| +30 | -45 | 28.5 | 80.2 | 80.2 | 80.3 | 26.9 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +30 | -30 | 33.5 | 100.3 | 100.3 | 124.7 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| +30 | -15 | 36.9 | 93.4 | 93.4 | 124.0 | 97.1 | 20.5 | >=150 | >=150 | 92.2 | >=150 |
| +30 | +0 | 25.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +15 | 32.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +30 | 32.5 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +45 | 29.1 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +60 | 33.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +75 | 24.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| +30 | +85 | 23.9 | 80.7 | 80.7 | 123.1 | 97.2 | 20.7 | >=150 | >=150 | 77.8 | >=150 |
| +30 | +90 | 23.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +45 | -90 | 27.8 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +45 | -85 | 40.8 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +45 | -75 | 29.8 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +45 | -60 | 27.5 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +45 | -45 | 32.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| +45 | -30 | 35.2 | 94.5 | 94.5 | 124.1 | 97.1 | 20.5 | >=150 | >=150 | 93.6 | >=150 |
| +45 | -15 | 34.4 | 97.1 | 97.1 | 124.3 | 97.1 | 20.1 | >=150 | >=150 | 96.5 | >=150 |
| +45 | +0 | 36.9 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +15 | 37.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +30 | 35.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +45 | 29.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +60 | 35.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +75 | 33.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +85 | 26.1 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +45 | +90 | 10.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +60 | -90 | 20.4 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +60 | -85 | 22.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +60 | -75 | 26.6 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +60 | -60 | 38.7 | 100.8 | 100.8 | 125.0 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| +60 | -45 | 29.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.3 | >=150 | >=150 | 77.2 | >=150 |
| +60 | -30 | 33.7 | 87.1 | 87.1 | 123.5 | 97.1 | 20.5 | >=150 | >=150 | 85.1 | >=150 |
| +60 | -15 | 37.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +0 | 39.0 | 85.4 | 85.4 | 123.4 | 97.9 | 21.2 | >=150 | >=150 | 83.1 | >=150 |
| +60 | +15 | 39.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +30 | 37.7 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +45 | 33.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +60 | 39.8 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +75 | 25.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.7 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +85 | 21.0 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +60 | +90 | 17.0 | 81.5 | 81.5 | 123.2 | 97.3 | 20.8 | >=150 | >=150 | 78.7 | >=150 |
| +75 | -90 | 21.4 | 100.8 | 100.8 | 125.2 | 97.4 | 20.9 | >=150 | >=150 | 99.7 | >=150 |
| +75 | -85 | 32.0 | 100.8 | 100.8 | 125.2 | 97.1 | 20.6 | >=150 | >=150 | 99.7 | >=150 |
| +75 | -75 | 33.9 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| +75 | -60 | 36.1 | 100.8 | 100.8 | 125.2 | 97.1 | 20.1 | >=150 | >=150 | 99.7 | >=150 |
| +75 | -45 | 38.2 | 100.8 | 100.8 | 125.2 | 97.1 | 20.1 | >=150 | >=150 | 99.7 | >=150 |
| +75 | -30 | 44.9 | 99.5 | 99.5 | 62.4 | 21.3 | 0.0 | >=150 | >=150 | 99.5 | >=150 |
| +75 | -15 | 36.4 | 80.2 | 80.2 | 77.2 | 83.6 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +0 | 34.7 | 80.2 | 80.2 | 61.8 | 65.7 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +15 | 37.0 | 80.2 | 80.2 | 45.4 | 86.4 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +30 | 45.6 | 80.2 | 80.2 | 123.1 | 54.5 | 0.4 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +45 | 40.2 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +60 | 40.7 | 80.2 | 80.2 | 123.1 | 97.1 | 20.4 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +75 | 28.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +85 | 26.6 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +75 | +90 | 26.8 | 83.6 | 83.6 | 123.3 | 97.6 | 21.1 | >=150 | >=150 | 81.0 | >=150 |
| +85 | -90 | 31.0 | 100.8 | 100.8 | 125.2 | 97.1 | 20.4 | >=150 | >=150 | 99.7 | >=150 |
| +85 | -85 | 26.9 | 100.8 | 100.8 | 125.2 | 97.1 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +85 | -75 | 27.5 | 100.8 | 100.8 | 125.2 | 97.1 | 20.5 | >=150 | >=150 | 99.7 | >=150 |
| +85 | -60 | 33.4 | 100.8 | 100.8 | 125.2 | 97.1 | 20.0 | >=150 | >=150 | 99.7 | >=150 |
| +85 | -45 | 27.0 | 93.1 | 93.1 | 123.9 | 97.1 | 19.9 | >=150 | >=150 | 92.0 | >=150 |
| +85 | -30 | 42.7 | 100.8 | 100.8 | 30.0 | 30.0 | 0.1 | >=150 | >=150 | 99.7 | >=150 |
| +85 | -15 | 34.3 | 80.2 | 80.2 | 67.2 | 23.0 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +0 | 40.4 | 80.2 | 80.2 | 60.0 | 31.1 | 0.1 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +15 | 40.6 | 80.2 | 80.2 | 101.3 | 21.1 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +30 | 42.4 | 80.2 | 80.2 | 123.1 | 31.6 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +45 | 33.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.1 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +60 | 49.4 | 80.2 | 80.2 | 123.1 | 97.1 | 20.0 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +75 | 29.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +85 | 24.2 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +85 | +90 | 40.8 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +90 | -90 | 25.7 | 100.8 | 100.8 | 125.2 | 97.4 | 20.9 | >=150 | >=150 | 99.7 | >=150 |
| +90 | -85 | 26.1 | 100.8 | 100.8 | 125.2 | 97.2 | 20.7 | >=150 | >=150 | 99.7 | >=150 |
| +90 | -75 | 41.4 | 100.8 | 100.8 | 125.2 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| +90 | -60 | 49.8 | 100.8 | 100.8 | 125.2 | 97.1 | 19.7 | >=150 | >=150 | 99.7 | >=150 |
| +90 | -45 | 38.6 | 97.2 | 97.2 | 124.3 | 97.1 | 19.7 | >=150 | >=150 | 96.7 | >=150 |
| +90 | -30 | 31.8 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +90 | -15 | 28.8 | 80.3 | 80.3 | 118.6 | 41.0 | 0.0 | >=150 | >=150 | 77.3 | >=150 |
| +90 | +0 | 38.0 | 99.6 | 99.6 | 105.9 | 20.9 | 0.0 | >=150 | >=150 | 99.5 | >=150 |
| +90 | +15 | 40.3 | 80.2 | 80.2 | 54.8 | 35.3 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +90 | +30 | 38.2 | 80.2 | 80.2 | 70.3 | 21.0 | 0.0 | >=150 | >=150 | 77.2 | >=150 |
| +90 | +45 | 34.6 | 80.2 | 80.2 | 123.1 | 97.1 | 19.8 | >=150 | >=150 | 77.2 | >=150 |
| +90 | +60 | 34.7 | 80.2 | 80.2 | 123.1 | 97.1 | 19.7 | >=150 | >=150 | 77.2 | >=150 |
| +90 | +75 | 29.4 | 80.3 | 80.3 | 123.1 | 97.1 | 20.5 | >=150 | >=150 | 77.3 | >=150 |
| +90 | +85 | 20.9 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |
| +90 | +90 | 26.3 | 80.2 | 80.2 | 123.1 | 97.1 | 20.6 | >=150 | >=150 | 77.2 | >=150 |


## Part c_s1 (1500 episodes, 1200000 states)

### c_s1 / all

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 184.4 | 184.4 | 198.7 | 294.3 | 0 (0) | 0 (0) | 84.0 | 90.0 | 108.2 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 181.4 | 181.4 | 203.5 | 297.8 | 0 (0) | 0 (0) | 86.5 | 100.9 | 107.7 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 184.9 | 184.9 | 200.3 | 296.5 | 0 (0) | 0 (0) | 86.5 | 92.6 | 111.2 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 183.4 | 183.4 | 206.4 | 299.6 | 0 (0) | 0 (0) | 89.0 | 103.8 | 110.6 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 184.8 | 184.8 | 200.1 | 293.4 | 0 (0) | 0 (0) | 86.2 | 92.4 | 111.2 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 184.0 | 184.0 | 206.4 | 296.5 | 0 (0) | 0 (0) | 88.8 | 103.7 | 110.6 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 185.7 | 185.7 | 199.2 | 296.0 | 0 (0) | 0 (0) | 85.0 | 91.0 | 109.4 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 183.0 | 183.0 | 204.6 | 299.0 | 0 (0) | 0 (0) | 87.5 | 102.1 | 109.0 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 150.3 | 150.3 | 165.2 | 195.3 | 0 (0) | 0 (0) | 84.0 | 90.0 | 108.2 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 136.5 | 136.5 | 163.9 | 198.4 | 0 (0) | 0 (0) | 86.5 | 100.9 | 107.7 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 149.7 | 149.7 | 165.3 | 196.6 | 0 (0) | 0 (0) | 84.6 | 90.7 | 109.3 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 136.4 | 136.4 | 163.6 | 198.8 | 0 (0) | 0 (0) | 87.2 | 101.9 | 108.9 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 148.1 | 148.1 | 163.8 | 196.3 | 0 (0) | 0 (0) | 84.7 | 90.7 | 109.3 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 134.9 | 134.9 | 162.1 | 197.7 | 0 (0) | 0 (0) | 87.2 | 101.9 | 108.9 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 146.9 | 146.9 | 162.7 | 195.9 | 0 (0) | 0 (0) | 85.1 | 91.1 | 109.4 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 133.8 | 133.8 | 160.8 | 197.1 | 0 (0) | 0 (0) | 87.6 | 102.1 | 109.0 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | -31.2 | -31.1 | 47.7 | 126.9 | 414 (5) | 494 (6) | 123.3 | 123.7 | 125.9 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | -31.2 | -31.1 | -23.3 | 116.6 | 3425 (11) | 3715 (12) | 123.5 | 124.7 | 125.9 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | -33.5 | -33.4 | 46.4 | 124.8 | 410 (5) | 483 (6) | 122.9 | 123.3 | 125.4 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | -33.5 | -33.5 | -25.3 | 115.3 | 3460 (11) | 3720 (12) | 123.1 | 123.9 | 125.2 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | -31.2 | -31.2 | 48.6 | 127.0 | 402 (4) | 477 (6) | 122.7 | 123.0 | 125.1 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | -31.2 | -31.2 | -22.9 | 117.3 | 3390 (11) | 3681 (12) | 122.8 | 123.8 | 125.0 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | -28.3 | -28.3 | 51.7 | 129.9 | 394 (4) | 443 (6) | 122.7 | 123.0 | 125.1 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | -28.3 | -28.2 | -19.9 | 120.2 | 3273 (11) | 3599 (12) | 122.8 | 123.7 | 125.0 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | -29.1 | -29.1 | 41.6 | 125.3 | 637 (4) | 695 (5) | 97.6 | 98.0 | 101.8 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | -31.1 | -31.1 | -20.0 | 111.9 | 3445 (10) | 3976 (11) | 97.6 | 99.3 | 102.3 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | -31.5 | -31.5 | 39.1 | 123.1 | 644 (4) | 735 (6) | 98.1 | 98.5 | 102.3 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | -33.4 | -33.4 | -22.4 | 109.0 | 3511 (11) | 4086 (11) | 98.1 | 99.8 | 102.7 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | -33.2 | -33.2 | 37.4 | 121.9 | 652 (4) | 780 (6) | 98.9 | 99.3 | 103.2 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | -35.0 | -35.0 | -24.1 | 107.3 | 3612 (11) | 4144 (11) | 99.0 | 100.6 | 103.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | -109.8 | -109.8 | -21.0 | 54.3 | 2080 (12) | 2514 (18) | 20.6 | 21.3 | 24.6 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | -111.5 | -111.5 | -103.9 | 43.4 | 6532 (21) | 7071 (26) | 20.9 | 22.3 | 25.1 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | -112.2 | -112.2 | -23.4 | 51.8 | 2391 (13) | 2557 (18) | 21.0 | 21.7 | 25.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | -113.9 | -113.8 | -106.4 | 41.2 | 6584 (22) | 7134 (29) | 21.4 | 22.7 | 25.5 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | -113.9 | -113.5 | -25.0 | 50.0 | 2401 (14) | 2580 (19) | 21.8 | 22.5 | 25.8 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | -115.4 | -115.3 | -108.2 | 39.8 | 6748 (24) | 7246 (29) | 22.1 | 23.4 | 26.3 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | -27.7 | -27.7 | -17.0 | 19.9 | 4037 (12) | 4426 (15) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -19.1 | -19.1 | -7.0 | 19.9 | 1630 (13) | 1994 (18) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | -28.0 | -28.0 | -17.5 | 21.4 | 4065 (12) | 4428 (15) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -19.3 | -19.3 | -7.1 | 21.4 | 1668 (13) | 1994 (18) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -29.3 | -29.3 | -23.2 | 173.5 | 4722 (25) | 4850 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -33.6 | -32.5 | -20.4 | 174.8 | 3158 (23) | 3820 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -28.9 | -28.9 | -23.2 | 174.9 | 4724 (25) | 4850 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -33.8 | -32.7 | -20.4 | 175.9 | 3159 (23) | 3825 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 170.2 | 170.2 | 178.4 | 207.3 | 0 (0) | 0 (0) | 81.5 | 88.3 | 110.0 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 169.7 | 169.7 | 180.6 | 213.3 | 0 (0) | 0 (0) | 84.3 | 101.1 | 109.5 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -29.2 | -29.2 | -22.6 | 173.1 | 4699 (25) | 4847 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -33.3 | -32.0 | -19.9 | 174.5 | 3112 (23) | 3804 (25) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### c_s1 / strike episodes (all; terrain dense <= 0, legs <= 3 mm)

- S2|hwright|t20|p60 terrain: 5 / 1500 episodes (414 steps, info); worst: table_0p4572__rod_min first 4.78 s, protrusion 31.18 mm; table_0p4572__random first 3.68 s, protrusion 31.16 mm; table_0p4572__rod_min first 6.24 s, protrusion 30.75 mm
- S2|hwleft|t20|p60 terrain: 11 / 1500 episodes (3425 steps, info); worst: table_0p4572__rod_min first 6.66 s, protrusion 31.18 mm; table_0p4572__rod_min first 5.2 s, protrusion 31.17 mm; table_0p4572__rod_min first 4.32 s, protrusion 31.15 mm
- S2|hwright|t10|p50 terrain: 5 / 1500 episodes (410 steps, info); worst: table_0p4572__rod_min first 4.82 s, protrusion 33.48 mm; table_0p4572__random first 3.72 s, protrusion 33.44 mm; table_0p4572__rod_min first 6.3 s, protrusion 33.1 mm
- S2|hwleft|t10|p50 terrain: 11 / 1500 episodes (3460 steps, info); worst: table_0p4572__rod_min first 6.74 s, protrusion 33.47 mm; table_0p4572__rod_min first 3.46 s, protrusion 33.44 mm; table_0p4572__rod_min first 5.34 s, protrusion 33.43 mm
- S2|hwright|t10|p60 terrain: 4 / 1500 episodes (402 steps, info); worst: table_0p4572__rod_min first 4.82 s, protrusion 31.19 mm; table_0p4572__random first 3.72 s, protrusion 31.15 mm; table_0p4572__rod_min first 6.28 s, protrusion 30.87 mm
- S2|hwleft|t10|p60 terrain: 11 / 1500 episodes (3390 steps, info); worst: table_0p4572__rod_min first 4.36 s, protrusion 31.19 mm; table_0p4572__rod_min first 6.72 s, protrusion 31.18 mm; table_0p4572__rod_min first 5.34 s, protrusion 31.15 mm
- S2|hwright|t10|p70 terrain: 4 / 1500 episodes (394 steps, info); worst: table_0p4572__rod_min first 4.84 s, protrusion 28.27 mm; table_0p4572__random first 3.72 s, protrusion 28.25 mm; table_0p4572__rod_min first 6.3 s, protrusion 27.95 mm
- S2|hwleft|t10|p70 terrain: 11 / 1500 episodes (3273 steps, info); worst: table_0p4572__rod_min first 4.36 s, protrusion 28.29 mm; table_0p4572__rod_min first 6.74 s, protrusion 28.28 mm; table_0p4572__rod_min first 5.34 s, protrusion 28.25 mm
- S3|hwright|t0|p60 terrain: 4 / 1500 episodes (637 steps, info); worst: table_0p4572__rod_min first 3.86 s, protrusion 29.12 mm; table_0p4572__random first 3.24 s, protrusion 28.88 mm; table_0p4572__rod_min first 4.02 s, protrusion 28.59 mm
- S3|hwleft|t0|p60 terrain: 10 / 1500 episodes (3445 steps, info); worst: table_0p4572__rod_min first 3.08 s, protrusion 31.13 mm; table_0p4572__rod_min first 3.16 s, protrusion 29.56 mm; table_0p4572__random first 2.78 s, protrusion 29.51 mm
- S3|hwright|t0|p50 terrain: 4 / 1500 episodes (644 steps, info); worst: table_0p4572__rod_min first 3.86 s, protrusion 31.52 mm; table_0p4572__random first 3.24 s, protrusion 31.3 mm; table_0p4572__rod_min first 4.04 s, protrusion 31.02 mm
- S3|hwleft|t0|p50 terrain: 11 / 1500 episodes (3511 steps, info); worst: table_0p4572__rod_min first 3.08 s, protrusion 33.41 mm; table_0p4572__rod_min first 3.16 s, protrusion 31.97 mm; table_0p4572__random first 2.78 s, protrusion 31.28 mm
- S3|hwright|t0|p40 terrain: 4 / 1500 episodes (652 steps, info); worst: table_0p4572__rod_min first 3.86 s, protrusion 33.25 mm; table_0p4572__random first 3.24 s, protrusion 33.03 mm; table_0p4572__rod_min first 4.04 s, protrusion 32.77 mm
- S3|hwleft|t0|p40 terrain: 11 / 1500 episodes (3612 steps, info); worst: table_0p4572__rod_min first 3.08 s, protrusion 34.99 mm; table_0p4572__rod_min first 3.16 s, protrusion 33.69 mm; table_0p4572__random first 2.78 s, protrusion 32.92 mm
- S4|hwright|t0|p60 terrain: 12 / 1500 episodes (2080 steps, info); worst: table_0p4572__rod_min first 6.38 s, protrusion 109.82 mm; table_0p4572__random first 3.12 s, protrusion 109.3 mm; table_0p4572__random first 3.68 s, protrusion 78.42 mm
- S4|hwleft|t0|p60 terrain: 21 / 1500 episodes (6532 steps, info); worst: table_0p4572__rod_min first 4.3 s, protrusion 111.51 mm; table_0p4572__rod_min first 4.38 s, protrusion 111.51 mm; table_0p4572__rod_min first 5.46 s, protrusion 111.44 mm
- S4|hwright|t0|p50 terrain: 13 / 1500 episodes (2391 steps, info); worst: table_0p4572__rod_min first 6.38 s, protrusion 112.23 mm; table_0p4572__random first 3.12 s, protrusion 111.71 mm; table_0p4572__random first 3.68 s, protrusion 80.8 mm
- S4|hwleft|t0|p50 terrain: 22 / 1500 episodes (6584 steps, info); worst: table_0p4572__rod_min first 4.38 s, protrusion 113.86 mm; table_0p4572__rod_min first 4.3 s, protrusion 113.79 mm; table_0p4572__rod_min first 2.9 s, protrusion 113.46 mm
- S4|hwright|t0|p40 terrain: 14 / 1500 episodes (2401 steps, info); worst: table_0p4572__rod_min first 6.38 s, protrusion 113.87 mm; table_0p4572__random first 3.14 s, protrusion 113.43 mm; table_0p4572__random first 3.68 s, protrusion 82.5 mm
- S4|hwleft|t0|p40 terrain: 24 / 1500 episodes (6748 steps, info); worst: table_0p4572__rod_min first 4.38 s, protrusion 115.42 mm; table_0p4572__rod_min first 2.9 s, protrusion 115.24 mm; table_0p4572__rod_min first 4.18 s, protrusion 114.8 mm
- E1|hwrear|t0|p60 terrain: 12 / 1500 episodes (4037 steps, info); worst: ground__knee_folded first 8.82 s, protrusion 27.69 mm; ground__knee_folded first 6.9 s, protrusion 27.52 mm; ground__knee_folded first 8.06 s, protrusion 22.96 mm
- E1|hwfront|t0|p60 terrain: 13 / 1500 episodes (1630 steps, info); worst: ground__knee_folded first 7.54 s, protrusion 19.15 mm; ground__knee_folded first 7.98 s, protrusion 15.31 mm; ground__knee_folded first 7.16 s, protrusion 14.54 mm
- E1|hwrear|t0|p70 terrain: 12 / 1500 episodes (4065 steps, info); worst: ground__knee_folded first 8.82 s, protrusion 28.0 mm; ground__knee_folded first 6.9 s, protrusion 26.61 mm; ground__knee_folded first 8.06 s, protrusion 22.39 mm
- E1|hwfront|t0|p70 terrain: 13 / 1500 episodes (1668 steps, info); worst: ground__knee_folded first 7.54 s, protrusion 19.34 mm; ground__knee_folded first 7.98 s, protrusion 16.45 mm; ground__knee_folded first 7.3 s, protrusion 15.22 mm
- E2|hwrear|t0|p60 terrain: 25 / 1500 episodes (4722 steps, info); worst: ground__knee_folded first 8.12 s, protrusion 29.26 mm; ground__knee_folded first 9.0 s, protrusion 28.98 mm; ground__knee_folded first 6.3 s, protrusion 28.98 mm
- E2|hwfront|t0|p60 terrain: 23 / 1500 episodes (3158 steps, info); worst: table_0p4572__random first 6.9 s, protrusion 33.62 mm; ground__knee_folded first 6.36 s, protrusion 32.49 mm; ground__knee_folded first 6.98 s, protrusion 30.96 mm
- E2|hwrear|t0|p70 terrain: 25 / 1500 episodes (4724 steps, info); worst: ground__knee_folded first 7.64 s, protrusion 28.87 mm; ground__knee_folded first 8.12 s, protrusion 28.83 mm; ground__knee_folded first 9.0 s, protrusion 28.77 mm
- E2|hwfront|t0|p70 terrain: 23 / 1500 episodes (3159 steps, info); worst: table_0p4572__random first 6.9 s, protrusion 33.8 mm; ground__knee_folded first 6.36 s, protrusion 32.67 mm; ground__knee_folded first 6.98 s, protrusion 30.11 mm
- C0e|hwrear|t0|p55 terrain: 25 / 1500 episodes (4699 steps, info); worst: ground__knee_folded first 8.12 s, protrusion 29.19 mm; ground__knee_folded first 9.0 s, protrusion 28.81 mm; ground__knee_folded first 6.3 s, protrusion 28.56 mm
- C0e|hwfront|t0|p55 terrain: 23 / 1500 episodes (3112 steps, info); worst: table_0p4572__random first 6.9 s, protrusion 33.26 mm; ground__knee_folded first 6.36 s, protrusion 31.88 mm; ground__knee_folded first 6.98 s, protrusion 30.77 mm

### c_s1 / per K3 cell: min TERRAIN (dense) (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 181.4 | 190.6 | 189.3 | 299.3 | 204.4 | -27.7 | -32.5 | 169.7 | -31.9 |
| ground__random | 100 | 210.6 | 150.6 | 103.2 | 109.9 | 24.4 | 24.4 | -15.2 | 179.8 | -15.0 |
| ground__rod_min | 100 | 283.1 | 157.2 | 103.4 | 104.0 | 20.9 | 152.5 | 410.3 | 384.2 | 409.4 |
| table_0p4572__knee_folded | 100 | 595.0 | 466.0 | 407.5 | 166.8 | 335.9 | 19.9 | 276.9 | 700.0 | 276.1 |
| table_0p4572__random | 100 | 284.6 | 150.3 | -31.2 | -29.5 | -109.3 | -10.9 | -33.6 | 393.8 | -33.3 |
| table_0p4572__rod_min | 100 | 286.8 | 145.8 | -31.2 | -31.1 | -111.5 | 19.9 | 276.9 | 395.9 | 276.1 |
| table_0p635__knee_folded | 100 | 777.6 | 648.4 | 601.0 | 602.6 | 522.5 | 19.9 | 276.9 | 884.5 | 276.1 |
| table_0p635__random | 100 | 289.0 | 156.7 | 51.7 | 29.3 | 18.1 | 19.8 | 276.8 | 399.4 | 276.0 |
| table_0p635__rod_min | 100 | 272.3 | 136.5 | 40.8 | 40.8 | -42.8 | 19.9 | 276.9 | 386.5 | 276.1 |
| table_0p6985__knee_folded | 100 | 837.7 | 708.7 | 666.6 | 658.0 | 584.2 | 19.9 | 276.9 | 940.1 | 276.0 |
| table_0p6985__random | 100 | 346.9 | 207.2 | 147.0 | 111.6 | 66.9 | 19.9 | 276.9 | 451.9 | 276.1 |
| table_0p6985__rod_min | 100 | 310.1 | 180.9 | 108.2 | 104.5 | 41.7 | 19.9 | 276.9 | 411.3 | 276.0 |
| table_0p762__knee_folded | 100 | 904.4 | 775.4 | 728.3 | 722.8 | 643.2 | 19.9 | 276.9 | 1007.5 | 276.0 |
| table_0p762__random | 100 | 332.2 | 203.2 | 128.7 | 87.4 | 73.6 | 19.8 | 276.8 | 434.4 | 275.9 |
| table_0p762__rod_min | 100 | 293.8 | 164.8 | 62.0 | 57.1 | 4.2 | 19.9 | 276.9 | 396.6 | 276.0 |

### c_s1 / per K3 cell: min TERRAIN corner (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 181.4 | 190.6 | 189.3 | 299.3 | 204.4 | -27.7 | -32.5 | 169.7 | -31.9 |
| ground__random | 100 | 210.6 | 150.6 | 103.2 | 109.9 | 24.5 | 24.4 | -10.7 | 179.8 | -10.1 |
| ground__rod_min | 100 | 283.1 | 157.2 | 103.4 | 104.0 | 21.0 | 152.5 | 410.3 | 384.2 | 409.4 |
| table_0p4572__knee_folded | 100 | 595.0 | 466.0 | 407.5 | 167.1 | 335.9 | 19.9 | 276.9 | 700.0 | 276.1 |
| table_0p4572__random | 100 | 284.7 | 150.3 | -31.1 | -29.4 | -109.3 | -10.9 | -32.3 | 393.8 | -32.0 |
| table_0p4572__rod_min | 100 | 286.8 | 145.8 | -31.1 | -31.1 | -111.5 | 19.9 | 276.9 | 396.2 | 276.1 |
| table_0p635__knee_folded | 100 | 777.6 | 648.4 | 601.0 | 602.6 | 522.5 | 19.9 | 276.9 | 884.5 | 276.1 |
| table_0p635__random | 100 | 289.0 | 156.7 | 51.7 | 29.3 | 18.1 | 19.8 | 276.8 | 399.4 | 276.0 |
| table_0p635__rod_min | 100 | 272.4 | 136.5 | 40.8 | 40.8 | -42.8 | 19.9 | 276.9 | 386.5 | 276.1 |
| table_0p6985__knee_folded | 100 | 837.7 | 708.7 | 666.6 | 658.0 | 584.2 | 19.9 | 276.9 | 940.1 | 276.0 |
| table_0p6985__random | 100 | 346.9 | 208.8 | 147.0 | 111.6 | 66.9 | 19.9 | 276.9 | 451.9 | 276.1 |
| table_0p6985__rod_min | 100 | 310.1 | 180.9 | 108.2 | 104.5 | 41.7 | 19.9 | 276.9 | 411.3 | 276.0 |
| table_0p762__knee_folded | 100 | 904.4 | 775.4 | 728.3 | 722.8 | 643.2 | 19.9 | 276.9 | 1007.5 | 276.0 |
| table_0p762__random | 100 | 332.2 | 203.2 | 128.7 | 87.4 | 73.6 | 19.8 | 276.8 | 434.4 | 275.9 |
| table_0p762__rod_min | 100 | 293.8 | 164.8 | 62.0 | 57.1 | 4.3 | 19.9 | 276.9 | 396.6 | 276.0 |

### c_s1 / per K3 cell: min LEGS (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 84.0 | 84.0 | 123.3 | 97.6 | 20.6 | >=150 | >=150 | 81.5 | >=150 |
| ground__random | 100 | 102.7 | 102.7 | 125.0 | 98.6 | 21.7 | >=150 | >=150 | 103.2 | >=150 |
| ground__rod_min | 100 | 102.0 | 102.0 | 125.1 | 98.8 | 21.1 | >=150 | >=150 | 101.4 | >=150 |
| table_0p4572__knee_folded | 100 | 107.6 | 107.6 | 125.8 | 102.5 | 25.3 | >=150 | >=150 | 109.3 | >=150 |
| table_0p4572__random | 100 | 85.5 | 85.5 | 123.4 | 97.7 | 20.7 | >=150 | >=150 | 83.2 | >=150 |
| table_0p4572__rod_min | 100 | 102.9 | 102.9 | 125.2 | 101.6 | 24.2 | >=150 | >=150 | 102.7 | >=150 |
| table_0p635__knee_folded | 100 | 110.0 | 110.0 | 126.4 | 103.1 | 25.4 | >=150 | >=150 | 112.3 | >=150 |
| table_0p635__random | 100 | 106.0 | 106.0 | 125.5 | 102.0 | 25.2 | >=150 | >=150 | 107.2 | >=150 |
| table_0p635__rod_min | 100 | 106.6 | 106.6 | 125.6 | 101.8 | 24.9 | >=150 | >=150 | 108.0 | >=150 |
| table_0p6985__knee_folded | 100 | 109.9 | 109.9 | 126.3 | 103.2 | 25.4 | >=150 | >=150 | 112.3 | >=150 |
| table_0p6985__random | 100 | 107.2 | 107.2 | 125.7 | 102.4 | 25.4 | >=150 | >=150 | 108.8 | >=150 |
| table_0p6985__rod_min | 100 | 106.2 | 106.2 | 125.5 | 102.1 | 25.3 | >=150 | >=150 | 107.5 | >=150 |
| table_0p762__knee_folded | 100 | 109.9 | 109.9 | 126.3 | 103.3 | 25.4 | >=150 | >=150 | 112.2 | >=150 |
| table_0p762__random | 100 | 106.4 | 106.4 | 125.6 | 102.2 | 25.3 | >=150 | >=150 | 107.7 | >=150 |
| table_0p762__rod_min | 100 | 107.8 | 107.8 | 125.8 | 102.3 | 25.2 | >=150 | >=150 | 109.5 | >=150 |


## Part c_s2 (1500 episodes, 1200000 states)

### c_s2 / all

| camera | terrain min (dense) | corner min | p0.1 | p1 | n<=0 (eps) | n<10 (eps) | legs min | p0.1 | p1 | n<=3 (eps) | n<10 (eps) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S0|hwright|t20|p70 | 176.6 | 176.6 | 204.4 | 302.1 | 0 (0) | 0 (0) | 84.7 | 96.5 | 108.6 | 0 (0) | 0 (0) |
| S0|hwleft|t20|p70 | 185.5 | 185.5 | 204.6 | 304.0 | 0 (0) | 0 (0) | 91.2 | 103.0 | 108.0 | 0 (0) | 0 (0) |
| S0|hwright|t0|p80 | 177.9 | 177.9 | 205.8 | 304.6 | 0 (0) | 0 (0) | 87.2 | 99.3 | 111.7 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p80 | 189.2 | 189.2 | 206.1 | 305.7 | 0 (0) | 0 (0) | 93.8 | 104.8 | 111.1 | 0 (0) | 0 (0) |
| S0|hwright|t0|p60 | 178.5 | 178.5 | 205.0 | 301.4 | 0 (0) | 0 (0) | 86.9 | 99.2 | 111.6 | 0 (0) | 0 (0) |
| S0|hwleft|t0|p60 | 188.3 | 188.3 | 205.7 | 302.6 | 0 (0) | 0 (0) | 93.6 | 104.7 | 111.0 | 0 (0) | 0 (0) |
| S0|hwright|t10|p80 | 178.9 | 178.9 | 205.1 | 304.1 | 0 (0) | 0 (0) | 85.6 | 97.7 | 109.8 | 0 (0) | 0 (0) |
| S0|hwleft|t10|p80 | 186.2 | 186.2 | 205.6 | 305.7 | 0 (0) | 0 (0) | 92.2 | 104.6 | 109.3 | 0 (0) | 0 (0) |
| S1|hwright|t20|p70 | 142.5 | 142.6 | 161.2 | 191.0 | 0 (0) | 0 (0) | 84.7 | 96.5 | 108.6 | 0 (0) | 0 (0) |
| S1|hwleft|t20|p70 | 138.6 | 138.6 | 164.7 | 223.9 | 0 (0) | 0 (0) | 91.2 | 103.0 | 108.0 | 0 (0) | 0 (0) |
| S1|hwright|t10|p70 | 142.5 | 142.6 | 161.9 | 191.3 | 0 (0) | 0 (0) | 85.3 | 97.4 | 109.7 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p70 | 138.6 | 138.6 | 164.6 | 224.7 | 0 (0) | 0 (0) | 91.9 | 104.5 | 109.2 | 0 (0) | 0 (0) |
| S1|hwright|t10|p60 | 141.0 | 141.2 | 160.4 | 190.0 | 0 (0) | 0 (0) | 85.3 | 97.4 | 109.8 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p60 | 137.2 | 137.2 | 163.1 | 223.3 | 0 (0) | 0 (0) | 91.9 | 104.5 | 109.2 | 0 (0) | 0 (0) |
| S1|hwright|t10|p50 | 139.8 | 140.0 | 159.1 | 188.7 | 0 (0) | 0 (0) | 85.7 | 97.7 | 109.9 | 0 (0) | 0 (0) |
| S1|hwleft|t10|p50 | 136.1 | 136.1 | 162.1 | 222.1 | 0 (0) | 0 (0) | 92.3 | 104.7 | 109.4 | 0 (0) | 0 (0) |
| S2|hwright|t20|p60 | -30.6 | -30.6 | -11.5 | 124.8 | 1846 (7) | 2112 (8) | 123.4 | 124.2 | 126.0 | 0 (0) | 0 (0) |
| S2|hwleft|t20|p60 | -31.2 | -31.2 | -23.4 | 119.0 | 3812 (12) | 4581 (14) | 123.8 | 125.1 | 125.9 | 0 (0) | 0 (0) |
| S2|hwright|t10|p50 | -32.3 | -32.3 | -13.4 | 123.6 | 1848 (8) | 2114 (9) | 123.0 | 123.8 | 125.5 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p50 | -33.5 | -33.5 | -25.3 | 120.0 | 3741 (12) | 4355 (14) | 123.4 | 124.2 | 125.3 | 0 (0) | 0 (0) |
| S2|hwright|t10|p60 | -29.9 | -29.9 | -11.0 | 125.6 | 1813 (7) | 2075 (8) | 122.7 | 123.5 | 125.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p60 | -31.2 | -31.2 | -22.1 | 121.6 | 3659 (12) | 4320 (14) | 123.1 | 124.0 | 125.1 | 0 (0) | 0 (0) |
| S2|hwright|t10|p70 | -27.4 | -27.4 | -8.1 | 128.5 | 1722 (7) | 1987 (8) | 122.7 | 123.5 | 125.2 | 0 (0) | 0 (0) |
| S2|hwleft|t10|p70 | -28.3 | -28.3 | -19.2 | 124.3 | 3522 (12) | 4188 (13) | 123.1 | 124.0 | 125.0 | 0 (0) | 0 (0) |
| S3|hwright|t0|p60 | -31.1 | -31.1 | -8.3 | 118.3 | 1529 (7) | 2302 (8) | 97.5 | 98.2 | 102.1 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p60 | -30.3 | -30.3 | -23.1 | 117.8 | 4136 (12) | 5007 (13) | 98.3 | 100.5 | 102.3 | 0 (0) | 0 (0) |
| S3|hwright|t0|p50 | -33.4 | -33.4 | -10.7 | 115.8 | 2029 (7) | 2407 (8) | 98.0 | 98.7 | 102.6 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p50 | -32.7 | -32.7 | -25.5 | 115.5 | 4416 (12) | 5109 (13) | 98.8 | 101.0 | 102.8 | 0 (0) | 0 (0) |
| S3|hwright|t0|p40 | -35.0 | -35.0 | -12.4 | 114.1 | 2110 (7) | 2461 (8) | 98.9 | 99.5 | 103.4 | 0 (0) | 0 (0) |
| S3|hwleft|t0|p40 | -34.4 | -34.4 | -27.2 | 113.8 | 4757 (13) | 5138 (13) | 99.6 | 101.9 | 103.6 | 0 (0) | 0 (0) |
| S4|hwright|t0|p60 | -109.7 | -109.6 | -83.2 | 42.6 | 5004 (17) | 5334 (18) | 20.5 | 21.4 | 24.9 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p60 | -112.0 | -112.0 | -99.4 | 45.6 | 6877 (22) | 7190 (23) | 21.1 | 23.5 | 25.1 | 0 (0) | 0 (0) |
| S4|hwright|t0|p50 | -111.9 | -111.9 | -85.5 | 41.2 | 5089 (17) | 5452 (18) | 20.9 | 21.8 | 25.3 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p50 | -114.2 | -114.2 | -102.1 | 43.1 | 6908 (22) | 7238 (24) | 21.5 | 23.9 | 25.5 | 0 (0) | 0 (0) |
| S4|hwright|t0|p40 | -113.2 | -113.2 | -87.2 | 39.5 | 5122 (17) | 5516 (18) | 21.7 | 22.6 | 26.1 | 0 (0) | 0 (0) |
| S4|hwleft|t0|p40 | -115.8 | -115.7 | -104.0 | 41.6 | 6868 (22) | 7251 (25) | 22.3 | 24.7 | 26.3 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p60 | -30.3 | -29.6 | -19.0 | 19.9 | 2320 (8) | 2535 (8) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p60 | -31.6 | -31.6 | 19.9 | 19.9 | 755 (6) | 859 (9) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwrear|t0|p70 | -30.3 | -29.2 | -19.2 | 21.4 | 2330 (8) | 2536 (8) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E1|hwfront|t0|p70 | -30.9 | -30.9 | 21.4 | 21.4 | 755 (7) | 856 (9) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p60 | -29.6 | -29.6 | -14.3 | 276.9 | 2640 (12) | 2731 (13) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p60 | -26.8 | -26.8 | -2.8 | 276.9 | 1381 (20) | 1863 (20) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwrear|t0|p70 | -29.7 | -29.7 | -14.8 | 278.4 | 2638 (12) | 2730 (13) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| E2|hwfront|t0|p70 | -27.6 | -27.6 | -3.1 | 278.4 | 1388 (20) | 1876 (20) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0s|hwright|t0|p54 | 173.4 | 173.4 | 186.7 | 398.5 | 0 (0) | 0 (0) | 82.2 | 95.9 | 110.5 | 0 (0) | 0 (0) |
| C0s|hwleft|t0|p54 | 167.3 | 167.3 | 188.4 | 401.4 | 0 (0) | 0 (0) | 89.7 | 103.2 | 109.9 | 0 (0) | 0 (0) |
| C0e|hwrear|t0|p55 | -29.1 | -29.1 | -13.7 | 276.1 | 2638 (12) | 2729 (13) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |
| C0e|hwfront|t0|p55 | -26.8 | -26.8 | -2.2 | 276.1 | 1345 (20) | 1837 (20) | >=150 | >=150 | >=150 | 0 (0) | 0 (0) |

### c_s2 / strike episodes (all; terrain dense <= 0, legs <= 3 mm)

- S2|hwright|t20|p60 terrain: 7 / 1500 episodes (1846 steps, info); worst: table_0p4572__rod_min first 3.26 s, protrusion 30.64 mm; table_0p4572__random first 13.32 s, protrusion 30.15 mm; table_0p4572__rod_min first 3.72 s, protrusion 27.91 mm
- S2|hwleft|t20|p60 terrain: 12 / 1500 episodes (3812 steps, info); worst: table_0p4572__rod_min first 3.38 s, protrusion 31.23 mm; table_0p4572__rod_min first 8.7 s, protrusion 31.19 mm; table_0p4572__rod_min first 3.66 s, protrusion 31.19 mm
- S2|hwright|t10|p50 terrain: 8 / 1500 episodes (1848 steps, info); worst: table_0p4572__random first 13.46 s, protrusion 32.29 mm; table_0p4572__rod_min first 3.32 s, protrusion 31.84 mm; table_0p4572__rod_min first 3.72 s, protrusion 30.04 mm
- S2|hwleft|t10|p50 terrain: 12 / 1500 episodes (3741 steps, info); worst: table_0p4572__rod_min first 3.44 s, protrusion 33.53 mm; table_0p4572__rod_min first 3.7 s, protrusion 33.46 mm; table_0p4572__random first 4.68 s, protrusion 32.61 mm
- S2|hwright|t10|p60 terrain: 7 / 1500 episodes (1813 steps, info); worst: table_0p4572__random first 13.44 s, protrusion 29.9 mm; table_0p4572__rod_min first 3.32 s, protrusion 29.62 mm; table_0p4572__rod_min first 3.72 s, protrusion 27.65 mm
- S2|hwleft|t10|p60 terrain: 12 / 1500 episodes (3659 steps, info); worst: table_0p4572__rod_min first 3.44 s, protrusion 31.23 mm; table_0p4572__rod_min first 3.7 s, protrusion 31.19 mm; table_0p4572__random first 4.68 s, protrusion 30.19 mm
- S2|hwright|t10|p70 terrain: 7 / 1500 episodes (1722 steps, info); worst: table_0p4572__rod_min first 3.34 s, protrusion 27.39 mm; table_0p4572__random first 13.46 s, protrusion 26.9 mm; table_0p4572__random first 5.36 s, protrusion 24.65 mm
- S2|hwleft|t10|p70 terrain: 12 / 1500 episodes (3522 steps, info); worst: table_0p4572__rod_min first 3.46 s, protrusion 28.32 mm; table_0p4572__rod_min first 3.7 s, protrusion 28.28 mm; table_0p4572__rod_min first 8.98 s, protrusion 28.27 mm
- S3|hwright|t0|p60 terrain: 7 / 1500 episodes (1529 steps, info); worst: table_0p4572__random first 10.04 s, protrusion 31.11 mm; table_0p4572__random first 3.0 s, protrusion 29.7 mm; table_0p4572__rod_min first 2.76 s, protrusion 28.76 mm
- S3|hwleft|t0|p60 terrain: 12 / 1500 episodes (4136 steps, info); worst: table_0p4572__rod_min first 3.86 s, protrusion 30.3 mm; table_0p4572__rod_min first 3.02 s, protrusion 28.76 mm; table_0p4572__random first 4.46 s, protrusion 28.41 mm
- S3|hwright|t0|p50 terrain: 7 / 1500 episodes (2029 steps, info); worst: table_0p4572__random first 10.1 s, protrusion 33.39 mm; table_0p4572__random first 3.02 s, protrusion 32.1 mm; table_0p4572__rod_min first 2.76 s, protrusion 31.17 mm
- S3|hwleft|t0|p50 terrain: 12 / 1500 episodes (4416 steps, info); worst: table_0p4572__rod_min first 3.88 s, protrusion 32.68 mm; table_0p4572__rod_min first 3.02 s, protrusion 31.21 mm; table_0p4572__random first 4.46 s, protrusion 30.83 mm
- S3|hwright|t0|p40 terrain: 7 / 1500 episodes (2110 steps, info); worst: table_0p4572__random first 10.12 s, protrusion 34.96 mm; table_0p4572__random first 3.02 s, protrusion 33.8 mm; table_0p4572__rod_min first 2.76 s, protrusion 32.9 mm
- S3|hwleft|t0|p40 terrain: 13 / 1500 episodes (4757 steps, info); worst: table_0p4572__rod_min first 3.88 s, protrusion 34.38 mm; table_0p4572__rod_min first 3.02 s, protrusion 32.98 mm; table_0p4572__random first 4.46 s, protrusion 32.56 mm
- S4|hwright|t0|p60 terrain: 17 / 1500 episodes (5004 steps, info); worst: table_0p4572__random first 14.12 s, protrusion 109.72 mm; table_0p4572__rod_min first 3.82 s, protrusion 109.03 mm; table_0p4572__rod_min first 3.54 s, protrusion 107.98 mm
- S4|hwleft|t0|p60 terrain: 22 / 1500 episodes (6877 steps, info); worst: table_0p4572__rod_min first 4.62 s, protrusion 112.0 mm; table_0p4572__rod_min first 7.44 s, protrusion 109.55 mm; table_0p4572__rod_min first 7.1 s, protrusion 108.68 mm
- S4|hwright|t0|p50 terrain: 17 / 1500 episodes (5089 steps, info); worst: table_0p4572__random first 14.12 s, protrusion 111.88 mm; table_0p4572__rod_min first 3.82 s, protrusion 111.43 mm; table_0p4572__rod_min first 3.56 s, protrusion 109.25 mm
- S4|hwleft|t0|p50 terrain: 22 / 1500 episodes (6908 steps, info); worst: table_0p4572__rod_min first 4.62 s, protrusion 114.24 mm; table_0p4572__rod_min first 7.46 s, protrusion 111.95 mm; table_0p4572__rod_min first 8.76 s, protrusion 109.77 mm
- S4|hwright|t0|p40 terrain: 17 / 1500 episodes (5122 steps, info); worst: table_0p4572__random first 14.14 s, protrusion 113.2 mm; table_0p4572__rod_min first 3.82 s, protrusion 113.15 mm; table_0p4572__rod_min first 3.56 s, protrusion 109.4 mm
- S4|hwleft|t0|p40 terrain: 22 / 1500 episodes (6868 steps, info); worst: table_0p4572__rod_min first 4.62 s, protrusion 115.82 mm; table_0p4572__rod_min first 7.46 s, protrusion 113.61 mm; table_0p4572__rod_min first 5.52 s, protrusion 111.5 mm
- E1|hwrear|t0|p60 terrain: 8 / 1500 episodes (2320 steps, info); worst: ground__knee_folded first 9.2 s, protrusion 30.27 mm; ground__random first 8.5 s, protrusion 29.61 mm; ground__knee_folded first 8.32 s, protrusion 26.38 mm
- E1|hwfront|t0|p60 terrain: 6 / 1500 episodes (755 steps, info); worst: ground__knee_folded first 6.88 s, protrusion 31.64 mm; ground__knee_folded first 13.66 s, protrusion 16.48 mm; ground__knee_folded first 9.66 s, protrusion 16.28 mm
- E1|hwrear|t0|p70 terrain: 8 / 1500 episodes (2330 steps, info); worst: ground__knee_folded first 9.2 s, protrusion 30.33 mm; ground__random first 8.5 s, protrusion 29.17 mm; ground__knee_folded first 8.32 s, protrusion 26.5 mm
- E1|hwfront|t0|p70 terrain: 7 / 1500 episodes (755 steps, info); worst: ground__knee_folded first 6.88 s, protrusion 30.88 mm; ground__knee_folded first 13.66 s, protrusion 17.04 mm; ground__knee_folded first 9.66 s, protrusion 15.81 mm
- E2|hwrear|t0|p60 terrain: 12 / 1500 episodes (2640 steps, info); worst: ground__knee_folded first 8.32 s, protrusion 29.62 mm; ground__random first 7.7 s, protrusion 27.95 mm; ground__knee_folded first 8.36 s, protrusion 27.13 mm
- E2|hwfront|t0|p60 terrain: 20 / 1500 episodes (1381 steps, info); worst: ground__knee_folded first 7.76 s, protrusion 26.83 mm; ground__knee_folded first 6.88 s, protrusion 23.27 mm; ground__rod_min first 8.98 s, protrusion 23.02 mm
- E2|hwrear|t0|p70 terrain: 12 / 1500 episodes (2638 steps, info); worst: ground__knee_folded first 8.32 s, protrusion 29.73 mm; ground__random first 7.7 s, protrusion 27.65 mm; ground__knee_folded first 8.36 s, protrusion 26.96 mm
- E2|hwfront|t0|p70 terrain: 20 / 1500 episodes (1388 steps, info); worst: ground__knee_folded first 7.76 s, protrusion 27.61 mm; ground__rod_min first 8.98 s, protrusion 22.97 mm; ground__knee_folded first 6.88 s, protrusion 22.55 mm
- C0e|hwrear|t0|p55 terrain: 12 / 1500 episodes (2638 steps, info); worst: ground__knee_folded first 8.32 s, protrusion 29.05 mm; ground__random first 7.7 s, protrusion 27.59 mm; ground__knee_folded first 8.36 s, protrusion 26.67 mm
- C0e|hwfront|t0|p55 terrain: 20 / 1500 episodes (1345 steps, info); worst: ground__knee_folded first 7.76 s, protrusion 26.78 mm; ground__knee_folded first 6.88 s, protrusion 23.03 mm; ground__rod_min first 8.98 s, protrusion 22.51 mm

### c_s2 / per K3 cell: min TERRAIN (dense) (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 185.5 | 188.2 | 190.5 | 335.1 | 288.7 | -31.6 | -29.6 | 167.3 | -29.1 |
| ground__random | 100 | 195.3 | 154.6 | 102.0 | 98.8 | 24.6 | -29.6 | -28.0 | 195.8 | -27.6 |
| ground__rod_min | 100 | 280.8 | 153.1 | 97.9 | 100.0 | 21.9 | -12.6 | -23.0 | 375.6 | -22.5 |
| table_0p4572__knee_folded | 100 | 596.8 | 467.8 | 417.8 | 138.7 | 344.3 | 19.9 | 276.9 | 703.2 | 276.1 |
| table_0p4572__random | 100 | 176.6 | 147.1 | -30.5 | -31.1 | -109.7 | 19.9 | 7.5 | 171.2 | 7.5 |
| table_0p4572__rod_min | 100 | 296.3 | 147.0 | -31.2 | -30.3 | -112.0 | 19.7 | 276.7 | 397.8 | 275.9 |
| table_0p635__knee_folded | 100 | 779.8 | 650.8 | 598.5 | 601.4 | 519.3 | 19.9 | 276.9 | 882.4 | 276.0 |
| table_0p635__random | 100 | 278.4 | 142.5 | 76.6 | 65.3 | -6.3 | 19.8 | 276.8 | 390.1 | 275.9 |
| table_0p635__rod_min | 100 | 276.0 | 138.6 | 58.6 | 58.7 | -24.4 | 19.9 | 276.9 | 388.7 | 276.1 |
| table_0p6985__knee_folded | 100 | 842.7 | 713.7 | 660.8 | 654.1 | 579.3 | 19.9 | 276.9 | 944.3 | 276.0 |
| table_0p6985__random | 100 | 279.6 | 148.8 | 86.2 | 42.2 | 16.0 | 19.8 | 276.7 | 390.5 | 275.8 |
| table_0p6985__rod_min | 100 | 292.1 | 162.8 | 108.9 | 102.1 | 29.7 | 19.9 | 276.9 | 401.2 | 276.1 |
| table_0p762__knee_folded | 100 | 903.8 | 774.8 | 720.5 | 724.4 | 647.0 | 19.8 | 276.8 | 1004.4 | 275.9 |
| table_0p762__random | 100 | 317.4 | 188.4 | 56.2 | 43.5 | 25.1 | 19.8 | 276.8 | 419.6 | 276.0 |
| table_0p762__rod_min | 100 | 299.8 | 173.7 | 85.1 | 71.2 | 20.0 | 19.9 | 276.9 | 411.5 | 276.1 |

### c_s2 / per K3 cell: min TERRAIN corner (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 185.5 | 188.2 | 190.5 | 335.1 | 288.7 | -31.6 | -29.6 | 167.3 | -29.1 |
| ground__random | 100 | 195.3 | 154.6 | 102.0 | 98.8 | 24.6 | -29.6 | -28.0 | 195.8 | -27.6 |
| ground__rod_min | 100 | 280.8 | 153.1 | 97.9 | 100.0 | 21.9 | -9.9 | -23.0 | 375.6 | -22.5 |
| table_0p4572__knee_folded | 100 | 596.8 | 467.8 | 417.8 | 138.7 | 344.3 | 19.9 | 276.9 | 703.2 | 276.1 |
| table_0p4572__random | 100 | 176.6 | 147.1 | -30.5 | -31.1 | -109.6 | 19.9 | 7.5 | 171.2 | 7.5 |
| table_0p4572__rod_min | 100 | 296.3 | 147.0 | -31.2 | -30.3 | -112.0 | 19.7 | 276.7 | 398.3 | 275.9 |
| table_0p635__knee_folded | 100 | 779.8 | 650.8 | 598.5 | 601.4 | 519.3 | 19.9 | 276.9 | 882.4 | 276.0 |
| table_0p635__random | 100 | 278.4 | 142.6 | 76.6 | 65.3 | -6.3 | 19.8 | 276.8 | 390.2 | 275.9 |
| table_0p635__rod_min | 100 | 276.6 | 138.6 | 58.6 | 58.7 | -24.4 | 19.9 | 276.9 | 388.7 | 276.1 |
| table_0p6985__knee_folded | 100 | 842.7 | 713.7 | 660.8 | 654.1 | 579.3 | 19.9 | 276.9 | 944.3 | 276.0 |
| table_0p6985__random | 100 | 279.6 | 148.8 | 86.3 | 42.2 | 16.0 | 19.8 | 276.7 | 390.8 | 275.8 |
| table_0p6985__rod_min | 100 | 292.1 | 162.8 | 108.9 | 102.1 | 29.7 | 19.9 | 276.9 | 401.2 | 276.1 |
| table_0p762__knee_folded | 100 | 903.8 | 774.8 | 720.5 | 724.4 | 647.0 | 19.8 | 276.8 | 1004.4 | 275.9 |
| table_0p762__random | 100 | 317.4 | 188.4 | 56.2 | 43.5 | 25.5 | 19.8 | 276.8 | 419.6 | 276.0 |
| table_0p762__rod_min | 100 | 299.8 | 173.7 | 85.1 | 71.8 | 20.0 | 19.9 | 276.9 | 411.5 | 276.1 |

### c_s2 / per K3 cell: min LEGS (mm, worse side; nominal cameras)

| cell | n envs | S0|t20|p70 | S1|t20|p70 | S2|t20|p60 | S3|t0|p60 | S4|t0|p60 | E1|t0|p60 | E2|t0|p60 | C0s|t0|p54 | C0e|t0|p55 |
|---|---|---|---|---|---|---|---|---|---|---|
| ground__knee_folded | 100 | 84.7 | 84.7 | 123.4 | 97.5 | 20.5 | >=150 | >=150 | 82.2 | >=150 |
| ground__random | 100 | 93.6 | 93.6 | 124.0 | 99.3 | 22.6 | >=150 | >=150 | 92.5 | >=150 |
| ground__rod_min | 100 | 89.0 | 89.0 | 123.6 | 98.0 | 20.9 | >=150 | >=150 | 87.2 | >=150 |
| table_0p4572__knee_folded | 100 | 108.3 | 108.3 | 125.9 | 102.7 | 25.3 | >=150 | >=150 | 110.1 | >=150 |
| table_0p4572__random | 100 | 99.4 | 99.4 | 124.5 | 99.5 | 22.8 | >=150 | >=150 | 99.3 | >=150 |
| table_0p4572__rod_min | 100 | 104.2 | 104.2 | 125.2 | 100.5 | 23.5 | >=150 | >=150 | 105.1 | >=150 |
| table_0p635__knee_folded | 100 | 109.8 | 109.8 | 126.3 | 103.1 | 25.4 | >=150 | >=150 | 112.1 | >=150 |
| table_0p635__random | 100 | 105.8 | 105.8 | 125.5 | 101.3 | 24.3 | >=150 | >=150 | 107.0 | >=150 |
| table_0p635__rod_min | 100 | 103.7 | 103.7 | 125.1 | 101.5 | 24.7 | >=150 | >=150 | 104.5 | >=150 |
| table_0p6985__knee_folded | 100 | 110.0 | 110.0 | 126.4 | 103.2 | 25.4 | >=150 | >=150 | 112.4 | >=150 |
| table_0p6985__random | 100 | 106.6 | 106.6 | 125.6 | 102.2 | 25.4 | >=150 | >=150 | 108.1 | >=150 |
| table_0p6985__rod_min | 100 | 106.0 | 106.0 | 125.5 | 102.1 | 25.2 | >=150 | >=150 | 107.3 | >=150 |
| table_0p762__knee_folded | 100 | 109.9 | 109.9 | 126.3 | 103.2 | 25.4 | >=150 | >=150 | 112.2 | >=150 |
| table_0p762__random | 100 | 107.9 | 107.9 | 125.9 | 102.6 | 25.4 | >=150 | >=150 | 109.7 | >=150 |
| table_0p762__rod_min | 100 | 105.9 | 105.9 | 125.5 | 102.0 | 25.2 | >=150 | >=150 | 107.2 | >=150 |

