# Floor-strike probe (PLAN step 9) -- read of `/home/nickmagus/krabby/krabby-research/.claude/worktrees/sen0581-cameras/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-10-26_sen0581_cameras/probe_floor/runs/full_20261027T094752Z_c`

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
- [full_20261027T094752Z_c] part c_s1: FK vs body_pos_w max 0.0149 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0029 / 0.0029 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.03 mm
  - part c_s1 dense terrain: 2286834 / 57600000 pairs cast (1.31e+09 rays, 19.0 s; c_min<screen 635003, bound-only 55795, table-edge-only 1596036); dense <= corner PASS (max excess 662.4991 mm; 29 excess pairs, 29 of them float ties on the table edge, kept at the corner value); corner -> dense max correction 660.97 mm, 102804 pairs > 1 mm, 345 > 10 mm; steps <= 0 corner 89304 -> dense 89379, < 10 mm 98897 -> 98968; every pair not cast >= 60.0 mm (bound)
- [full_20261027T094752Z_c] part c_s2: FK vs body_pos_w max 0.0148 mm over 20000 states (PASS <= 5 mm); corner re-cast (CPU vs Isaac) max |d| 0.0019 / 0.0019 mm (min / lowest-point; PASS <= 1 mm); leg-distance quantisation max err 0.024 mm
  - part c_s2 dense terrain: 2355540 / 57600000 pairs cast (1.34e+09 rays, 19.4 s; c_min<screen 645062, bound-only 49057, table-edge-only 1661421); dense <= corner PASS (max excess 679.3231 mm; 31 excess pairs, 31 of them float ties on the table edge, kept at the corner value); corner -> dense max correction 679.32 mm, 100244 pairs > 1 mm, 743 > 10 mm; steps <= 0 corner 94765 -> dense 94998, < 10 mm 106591 -> 106689; every pair not cast >= 60.0 mm (bound)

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

