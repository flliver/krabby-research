# Candidate ladder `2026-09-19_facing_tracking_ladder`

Plant **A15+B** (`assets/crab.usda (main)`), screen seed 3, confirm seed 2, 8000 iterations per screen.

Driver: `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/tools/run_candidates.py` (overlays on the `KRABBY_OMNI_PHASE` presets; the ledger is `ledger.json`, the user's answers go through `ledger_cli.py`).

`code_sha` `4c3f99c9a2c5f2799a9fb3ae425b70495df31cc97674543d4d4d1637974a4d11` · `candidates.yaml` sha256 `7303819ea5cf6895d82f9018c99058fa4bd70819aca31e5f443764116c839027`

| rank | id | kind | chain | change | conditional |
|---|---|---|---|---|---|
| 0 | B0 | baseline | scratch_1c | the incumbent recipe at equal compute | — |
| 1 | C1 | curriculum | curriculum | `{"chain":"curriculum"}` | `—` |
| 2 | C1b | curriculum | curriculum | `{"ang_scale":{"*_turn":0.3}}` | `decision(C1).chosen == REJECT and (decision(C1).floor_stage is None or decision(C1).floor_stage >= c4)` |
| 3 | C1c | curriculum | scratch_c6 | `{"chain":"scratch_c6"}` | `decision(C1).chosen == ADOPT` |
| 4 | C2 | reward | effective | `{"KRABBY_YAW_PROGRESS_W":"3.0"}` | `—` |
| 5 | C3a | kinematics | effective | `{"KRABBY_OMNI_ANG_VEL_MAX":"0.21","KRABBY_OMNI_CLOCK_TURN_R":"1.72"}` | `—` |
| 6 | C3b | kinematics | effective | `{"KRABBY_OMNI_ANG_VEL_CLIP":"0.12","KRABBY_OMNI_ANG_VEL_MAX":"0.18","KRABBY_OMNI_CLOCK_TURN_R":"2.0"}` | `decision(C3a).chosen != REJECT or decision(C3a).pooled_confidence in (uncertain, disputed)` |
| 7 | C4 | reward | effective | `{"KRABBY_OMNI_FACING_TURN_W":"0.8"}` | `—` |
| 8 | C5 | observation | effective | `{"KRABBY_OMNI_FACING_OBS_ENCODING":"sincos"}` | `—` |
| 9 | C6 | reward | effective | `{"KRABBY_OMNI_TRACK_FACING_SIGMA":"1.0"}` | `—` |
| 10 | C7 | kinematics | effective | `{"ang_scale":{"*_turn":0.3}}` | `recipe.has_pool and decision(C1b).chosen != ADOPT` |
| 11 | C8 | economy | effective | `{"curriculum":{"pool_edit":{"renormalise":true,"set_share":{"stand":0.05}}},"scratch_1c":{"overlay":{"KRABBY_OMNI_SLOTS":"0.05:0.65:0.1:0.2"},"stages":"all"},"scratch_c6":{"pool_edit":{"renormalise":true,"set_share":{"stand":0.05}}}}` | `—` |
| 12 | C9 | economy | effective | `{"KRABBY_OMNI_PROGRESS_W":"1.5"}` | `—` |
| 13 | C10 | seeding | effective | `{"KRABBY_OMNI_RSI_TURN_SOURCE":"2"}` | `screen.yaw_progress_turn_min < 0.10` |
| 14 | C11 | economy | effective | `{"KRABBY_OMNI_ANG_TURN_ONLY":"1"}` | `screen.track_ratio_move_tail < 0.45` |
| 15 | C12 | task_definition | effective | `{"KRABBY_OMNI_TRAVEL_FRAME":"body"}` | `—` |
| — | M1 | milestone | — | promote ['2a', '2b'] after C3b | — |
| — | M2 | milestone | — | promote ['2a', '2b'] after C7 | — |
| — | M3 | milestone | — | promote ['2a', '2b'] after C12 | — |

### X01:1c — B0 s3 (baseline) — 2026-09-19T14:15:50

- recipe `43dce3047225` on chain `scratch_1c`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{}`
- status **ok** | checkpoint `2026-09-19_11-12-21_seed3_X01_1c_A15pB/model_7999.pt` | resume `scratch (--from-scratch)` | 8000 its | wall 3.00 h
- smoke fail@2k 0.321 fail@end 0.448 coll@2k 0.000 ep_len@2k 1702.670
- training translation floor: track_ratio_mean (last 500 its) 0.637 (gate floor 0.6)
- exposure (ring): reach_edge 0.462 | reach_obst 0.338 | field_frac 0.133 (steps 249.667) | goals_passed 0.616
- terrain-promotion telemetry: track_ratio_mean 0.636 (move rows only 0.636) | heading_err_rms_mean 0.174 | block_steps_mean 71.605 | r_max_mean 2.205
- failure share flat 0.391 | obst 0.468 | campaign-wide 0.425
- slot fractions (logged): stand 0.145 | move 0.472 | turn 0.073 | move_turn 0.179 | rsi_frac_actual 0.207 | terrain_levels 0.973 | mean ep len 1666.261 | prints 8000
- slow canary (omni manifest): walking-hold tripod 0.384 (gated; by hold: back 0.604 / diag 0.384 / fwd 0.555 / lat_l 0.453 / move_turn 0.467 / stand 0.632 / turn_l90 0.598 / turn_r90 0.630; episode 0.545) | completion 0.560 | tracking 0.561 | falls 44/100 | pitch-fwd share 0.818
- per-direction speed_ratio: fwd 0.602 / lat_l 0.542 / diag 0.553 / back 0.611
- facing by hold (final rad/settle s/yaw-progress rad/s; progress is the gated turning number, net = signed net rotation toward the target): back 0.084/3.010/0.014 (net 0.021) | diag 0.193/3.420/-0.016 (net -0.002) | fwd 0.097/3.900/0.001 (net 0.009) | lat_l 0.091/2.600/0.000 (net 0.008) | move_turn 1.295/None/0.024 (net 0.024) | stand 0.089/2.650/-0.003 (net 0.002) | turn_l90 0.724/11.120/0.071 (net 0.072) | turn_r90 0.146/8.160/0.070 (net 0.062)
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.384 (need >= 0.4; by hold: back 0.604, diag 0.384, fwd 0.555, lat_l 0.453, move_turn 0.467, stand 0.632, turn_l90 0.598, turn_r90 0.630), completion 0.560 (need >= 0.7), yaw-progress rate turn_l90 0.071, turn_r90 0.070 rad/s (net turn_l90 0.072, turn_r90 0.062) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.542, diag 0.553, back 0.611, move_turn 0.441 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.637 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- floor PASS: dead_walker floor: track_ratio_mean 0.563 over its 800-1000 (need >= 0.350)

>>> ENTRY X01:1c

### experiment X01 — B0 s3 — ok — 2026-09-19T14:15:50

- recipe `43dce3047225` base `43dce3047225` chain `scratch_1c` seed 3
- stages ['X01:1c']
- screen: completion 0.560, tripod_dir 0.384, track tail 0.637
- replay: none

>>> ENTRY X01

### X02:1c — B0 s2 (baseline) — 2026-09-19T17:19:28

- recipe `43dce3047225` on chain `scratch_1c`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{}`
- status **ok** | checkpoint `2026-09-19_14-16-00_seed2_X02_1c_A15pB/model_7999.pt` | resume `scratch (--from-scratch)` | 8000 its | wall 3.00 h
- smoke fail@2k 0.255 fail@end 0.249 coll@2k 0.000 ep_len@2k 1703.001
- training translation floor: track_ratio_mean (last 500 its) 0.615 (gate floor 0.6)
- exposure (ring): reach_edge 0.512 | reach_obst 0.543 | field_frac 0.169 (steps 328.835) | goals_passed 0.700
- terrain-promotion telemetry: track_ratio_mean 0.611 (move rows only 0.614) | heading_err_rms_mean 0.159 | block_steps_mean 115.304 | r_max_mean 2.227
- failure share flat 0.261 | obst 0.263 | campaign-wide 0.237
- slot fractions (logged): stand 0.182 | move 0.461 | turn 0.156 | move_turn 0.144 | rsi_frac_actual 0.199 | terrain_levels 1.027 | mean ep len 1795.719 | prints 8000
- slow canary (omni manifest): walking-hold tripod 0.470 (gated; by hold: back 0.561 / diag 0.472 / fwd 0.589 / lat_l 0.504 / move_turn 0.470 / stand 0.663 / turn_l90 0.605 / turn_r90 0.660; episode 0.562) | completion 0.680 | tracking 0.510 | falls 32/100 | pitch-fwd share 0.781
- per-direction speed_ratio: fwd 0.628 / lat_l 0.462 / diag 0.542 / back 0.583
- facing by hold (final rad/settle s/yaw-progress rad/s; progress is the gated turning number, net = signed net rotation toward the target): back 0.097/4.260/0.005 (net 0.021) | diag 0.177/4.600/-0.009 (net 0.012) | fwd 0.087/2.220/-0.002 (net 0.005) | lat_l 0.092/4.350/-0.000 (net 0.004) | move_turn 1.029/1.280/0.054 (net 0.054) | stand 0.074/0.000/-0.003 (net 0.003) | turn_l90 0.549/11.810/0.081 (net 0.081) | turn_r90 0.108/9.880/0.084 (net 0.074)
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.470 (need >= 0.4; by hold: back 0.561, diag 0.472, fwd 0.589, lat_l 0.504, move_turn 0.470, stand 0.663, turn_l90 0.605, turn_r90 0.660), completion 0.680 (need >= 0.7), yaw-progress rate turn_l90 0.081, turn_r90 0.084 rad/s (net turn_l90 0.081, turn_r90 0.074) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.462, diag 0.542, back 0.583, move_turn 0.353 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.615 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- floor PASS: dead_walker floor: track_ratio_mean 0.552 over its 800-1000 (need >= 0.422)

>>> ENTRY X02:1c

### experiment X02 — B0 s2 — ok — 2026-09-19T17:19:28

- recipe `43dce3047225` base `43dce3047225` chain `scratch_1c` seed 2
- stages ['X02:1c']
- screen: completion 0.680, tripod_dir 0.472, track tail 0.615
- replay: none

>>> ENTRY X02

### X03:c1 — C1 s3 (candidate) — 2026-09-19T17:47:28

- recipe `241c786f0905` on chain `curriculum`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.2,fwd:0.8', 'KRABBY_OMNI_SLOTS': '0.2:0.8:0:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': '0', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-19_17-19-39_seed3_X03_c1_A15pB/model_999.pt` | resume `scratch (--from-scratch)` | 1000 its | wall 0.40 h
- smoke fail@2k 0.501 fail@end 0.501 coll@2k 0.000 ep_len@2k 1571.309
- training translation floor: track_ratio_mean (last 500 its) 0.664 (gate floor 0.6)
- exposure (ring): reach_edge 0.347 | reach_obst 0.243 | field_frac 0.171 (steps 309.147) | goals_passed 0.377
- terrain-promotion telemetry: track_ratio_mean 0.720 (move rows only 0.720) | heading_err_rms_mean 0.079 | block_steps_mean 59.770 | r_max_mean 4.910
- failure share flat 0.413 | obst 0.731 | campaign-wide 0.448
- slot fractions (logged): stand 0.155 | move 0.606 | turn 0.000 | move_turn 0.000 | rsi_frac_actual 0.210 | terrain_levels 0.973 | mean ep len 1616.915 | prints 1000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- curriculum: completion 0.380, tripod_dir 0.434; survival stand 1.000, fwd 0.810, lat_l 0.780, lat_r 0.750, back 0.630, turn_l90 0.590, turn_r90 0.570, move_turn 0.450, move_turn_r 0.400, diag 0.380; ratio back 0.597, diag 0.471, fwd 0.622, lat_l 0.194, lat_r 0.216, move_turn 0.420, move_turn_r 0.574
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.2,fwd:0.8 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=0 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.2:0.8:0:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: survival through fwd on curriculum: 0.810 (need >= 0.3)

>>> ENTRY X03:c1

### X03:c2 — C1 s3 (candidate) — 2026-09-19T18:14:59

- recipe `241c786f0905` on chain `curriculum`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.2,fwd:0.3,side_l:0.2,side_r:0.2,back:0.1', 'KRABBY_OMNI_SLOTS': '0.2:0.8:0:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-19_17-47-39_seed3_X03_c2_A15pB/model_1998.pt` | resume `model_999.pt` | 1000 its | wall 0.40 h
- smoke fail@2k 0.403 fail@end 0.403 coll@2k 0.000 ep_len@2k 1683.680
- training translation floor: track_ratio_mean (last 500 its) 0.567 (gate floor 0.6)
- exposure (ring): reach_edge 0.588 | reach_obst 0.458 | field_frac 0.228 (steps 426.999) | goals_passed 0.706
- terrain-promotion telemetry: track_ratio_mean 0.594 (move rows only 0.594) | heading_err_rms_mean 0.100 | block_steps_mean 89.747 | r_max_mean 2.509
- failure share flat 0.366 | obst 0.336 | campaign-wide 0.327
- slot fractions (logged): stand 0.241 | move 0.641 | turn 0.000 | move_turn 0.000 | rsi_frac_actual 0.214 | terrain_levels 0.973 | mean ep len 1747.189 | prints 1000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- curriculum: completion 0.000, tripod_dir None; survival stand 0.980, fwd 0.710, lat_l 0.670, lat_r 0.620, back 0.360, turn_l90 0.270, turn_r90 0.240, move_turn 0.070, move_turn_r 0.000, diag 0.000; ratio back 0.532, fwd 0.676, lat_l 0.365, lat_r 0.368, move_turn 0.411, move_turn_r 0.601
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.2,fwd:0.3,side_l:0.2,side_r:0.2,back:0.1 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.2:0.8:0:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c2: no incumbent trace yet -- this run seeds it (10 holds recorded)
- floor PASS: survival through back on curriculum: 0.360 (need >= 0.3)

>>> ENTRY X03:c2

### X03:c3 — C1 s3 (candidate) — 2026-09-19T18:38:59

- recipe `241c786f0905` on chain `curriculum`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2', 'KRABBY_OMNI_SLOTS': '0.15:0.65:0.2:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-19_18-15-09_seed3_X03_c3_A15pB/model_2997.pt` | resume `model_1998.pt` | 1000 its | wall 0.40 h
- smoke fail@2k 0.231 fail@end 0.231 coll@2k 0.000 ep_len@2k 1816.952
- training translation floor: track_ratio_mean (last 500 its) 0.623 (gate floor 0.6)
- exposure (ring): reach_edge 0.540 | reach_obst 0.422 | field_frac 0.199 (steps 372.691) | goals_passed 0.712
- terrain-promotion telemetry: track_ratio_mean 0.622 (move rows only 0.622) | heading_err_rms_mean 0.149 | block_steps_mean 80.947 | r_max_mean 2.492
- failure share flat 0.250 | obst 0.329 | campaign-wide 0.176
- slot fractions (logged): stand 0.107 | move 0.668 | turn 0.157 | move_turn 0.000 | rsi_frac_actual 0.248 | terrain_levels 0.973 | mean ep len 1872.151 | prints 1000
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.65:0.2:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c3: no incumbent trace yet -- this run seeds it (0 holds recorded)
- floor PASS: no floor at this stage

>>> ENTRY X03:c3

### X04:c1 — C1b s3 (candidate) — 2026-09-19T19:47:00

- recipe `e6d6786d1394` on chain `curriculum`, base `43dce3047225`, code_sha `4c3f99c9a2c5`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.2,fwd:0.8', 'KRABBY_OMNI_SLOTS': '0.2:0.8:0:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': '0', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-19_19-19-10_seed3_X04_c1_A15pB/model_999.pt` | resume `scratch (--from-scratch)` | 1000 its | wall 0.40 h
- smoke fail@2k 0.501 fail@end 0.501 coll@2k 0.000 ep_len@2k 1571.309
- training translation floor: track_ratio_mean (last 500 its) 0.664 (gate floor 0.6)
- exposure (ring): reach_edge 0.347 | reach_obst 0.243 | field_frac 0.171 (steps 309.147) | goals_passed 0.377
- terrain-promotion telemetry: track_ratio_mean 0.720 (move rows only 0.720) | heading_err_rms_mean 0.079 | block_steps_mean 59.770 | r_max_mean 4.910
- failure share flat 0.413 | obst 0.731 | campaign-wide 0.448
- slot fractions (logged): stand 0.155 | move 0.606 | turn 0.000 | move_turn 0.000 | rsi_frac_actual 0.210 | terrain_levels 0.973 | mean ep len 1616.915 | prints 1000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- curriculum: completion 0.380, tripod_dir 0.434; survival stand 1.000, fwd 0.810, lat_l 0.780, lat_r 0.750, back 0.630, turn_l90 0.590, turn_r90 0.570, move_turn 0.450, move_turn_r 0.400, diag 0.380; ratio back 0.597, diag 0.471, fwd 0.622, lat_l 0.194, lat_r 0.216, move_turn 0.420, move_turn_r 0.574
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.2,fwd:0.8 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=0 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.2:0.8:0:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: survival through fwd on curriculum: 0.810 (need >= 0.3)

>>> ENTRY X04:c1

## SQUASHED — rescore X03:c4 PASS — 2026-09-21T19:04:42

- squashed entry D05 (C1) (re-decided by the rescore of X03:c4 under eval_sha 74f93b91dc8b (PASS; cause f))
- squashed entry D07 (C1c) (transitive: conditional_refs ['C1'] include a candidate squashed in this pass (cause c))

## SQUASHED — rescore X04:c2 PASS — 2026-09-21T19:11:42

- squashed entry D06 (C1b) (re-decided by the rescore of X04:c2 under eval_sha 74f93b91dc8b (PASS; cause f))

### X03:c5 — C1 s3 (candidate) — 2026-09-21T19:47:43

- recipe `241c786f0905` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07,side_l_turn:0.04,side_r_turn:0.04', 'KRABBY_OMNI_SLOTS': '0.15:0.6:0.1:0.15', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_19-11-53_seed3_X03_c5_A15pB/model_5995.pt` | resume `model_4496.pt` | 1500 its | wall 0.60 h
- smoke fail@2k 0.398 fail@end 0.398 coll@2k 0.000 ep_len@2k 1617.085
- training translation floor: track_ratio_mean (last 500 its) 0.647 (gate floor 0.6)
- exposure (ring): reach_edge 0.622 | reach_obst 0.506 | field_frac 0.235 (steps 443.139) | goals_passed 0.836
- terrain-promotion telemetry: track_ratio_mean 0.653 (move rows only 0.658) | heading_err_rms_mean 0.167 | block_steps_mean 104.169 | r_max_mean 2.428
- failure share flat 0.343 | obst 0.325 | campaign-wide 0.412
- slot fractions (logged): stand 0.157 | move 0.451 | turn 0.073 | move_turn 0.088 | rsi_frac_actual 0.202 | terrain_levels 0.973 | mean ep len 1531.969 | prints 1500
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07,side_l_turn:0.04,side_r_turn:0.04 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.6:0.1:0.15 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: no floor at this stage

>>> ENTRY X03:c5

### X03:c6 — C1 s3 (candidate) — 2026-09-21T20:41:14

- recipe `241c786f0905` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_19-47-54_seed3_X03_c6_A15pB/model_7994.pt` | resume `model_5995.pt` | 2000 its | wall 0.77 h
- smoke fail@2k 0.205 fail@end 0.205 coll@2k 0.000 ep_len@2k 1779.171
- training translation floor: track_ratio_mean (last 500 its) 0.635 (gate floor 0.6)
- exposure (ring): reach_edge 0.610 | reach_obst 0.517 | field_frac 0.223 (steps 421.314) | goals_passed 0.826
- terrain-promotion telemetry: track_ratio_mean 0.631 (move rows only 0.645) | heading_err_rms_mean 0.186 | block_steps_mean 100.895 | r_max_mean 2.485
- failure share flat 0.250 | obst 0.315 | campaign-wide 0.214
- slot fractions (logged): stand 0.139 | move 0.493 | turn 0.068 | move_turn 0.185 | rsi_frac_actual 0.196 | terrain_levels 0.973 | mean ep len 1735.333 | prints 2000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 1.000 drift 0.099 [decisive]
- suite fwd: n 100 surv 0.720 ratio 0.717 tripod 0.512 [decisive]
- suite side: n 200 surv 0.980 ratio 0.437 tripod 0.469 (l: surv 0.980 ratio 0.444 tripod 0.465; r: surv 0.980 ratio 0.428 tripod 0.473) [decisive]
- suite back: n 100 surv 0.830 ratio 0.751 tripod 0.518 [decisive]
- suite diag: n 100 surv 0.810 ratio 0.594 tripod 0.453 [decisive]
- suite turn: n 200 surv 0.990 closed 0.185 progress 0.024 (l: surv 1.000 closed 0.179 progress 0.023; r: surv 0.980 closed 0.192 progress 0.025) [decisive]
- suite move_turn: n 200 surv 0.485 closed 0.024 progress 0.003 ratio 0.507 (l: surv 0.440 closed 0.002 progress -0.000 ratio 0.499; r: surv 0.530 closed 0.038 progress 0.006 ratio 0.539) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.409 (need >= 0.4; by hold: back 0.518, diag 0.453, fwd 0.512, lat_l 0.465, lat_r 0.473, move_turn 0.409, move_turn_r 0.435, settle 0.087, stand 0.527, turn_l90 0.585, turn_r90 0.590), completion 0.827 (need >= 0.7), yaw-progress rate turn_l90 0.023, turn_r90 0.025 rad/s (net turn_l90 0.023, turn_r90 0.026) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.444, diag 0.594, back 0.751, move_turn 0.499 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.635 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c6: no incumbent trace yet -- this run seeds it (7 categories recorded)
- floor PASS: no floor at this stage

>>> ENTRY X03:c6

## SQUASHED — D08 C1 -> REJECT — 2026-09-21T20:41:14

- restored entry D07 (skipped)

## D08 — C1 — REJECT (clear, decided) — 2026-09-21T20:41:14

- question: Does the user's additive capability curriculum (one command type at a time, floor shares kept, move+turn ramped 0.10 -> 0.15 -> 0.20) buy facing AND translation over the single-stage incumbent at the same 8000 iterations? CONFOUND: c4-c6 draw world-held move+turn at the 0.3 rad/s cap, which the plant cannot deliver at any commandable speed (caveat 1) -- C1b re-screens with a 70 % smaller turn demand and C1c separates the pool from the staging.
- experiment `X03` recipe `241c786f0905` base `43dce3047225` control `X01`
- why: WORSE on block F
- block F (F): z -5.376 vs R 3.194 -> WORSE (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.185 (delta -0.233, R_eval 0.045, R_seed 0.122, z -5.145)
  - cat.turn.yaw_progress: 0.054 -> 0.024 (delta -0.030, R_eval 0.005, R_seed 0.020, z -5.607)
- block F_mt (F_mt): z -0.820 vs R 4.118 -> TIE (k=2, missing [])
  - cat.move_turn.facing_closed: 0.050 -> 0.024 (delta -0.026, R_eval 0.044, R_seed 0.148, z -0.594)
  - cat.move_turn.yaw_progress: 0.008 -> 0.003 (delta -0.005, R_eval 0.005, R_seed 0.023, z -1.046)
- block T (T): z 0.259 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.ratio: 0.637 -> 0.717 (delta 0.080, R_eval 0.024, R_seed 0.026, z 3.281)
  - cat.side.ratio: 0.521 -> 0.437 (delta -0.084, R_eval 0.014, R_seed 0.058, z -6.003)
  - cat.back.ratio: 0.667 -> 0.751 (delta 0.084, R_eval 0.033, R_seed 0.006, z 2.579)
  - cat.diag.ratio: 0.567 -> 0.594 (delta 0.026, R_eval 0.022, R_seed 0.033, z 1.178)
- guard cat.stand.survival: 1.000 -> 1.000 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.850 -> 0.720 (R 0.135) -> TIE
- guard cat.side.survival: 0.990 -> 0.980 (R 0.051) -> TIE
- guard cat.back.survival: 0.900 -> 0.830 (R 0.120) -> TIE
- guard cat.diag.survival: 0.760 -> 0.810 (R 0.230) -> TIE
- guard cat.turn.survival: 0.995 -> 0.990 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.485 (R 0.116) -> TIE
- guard cat.move_turn.ratio: 0.467 -> 0.507 (R 0.058) -> TIE
- guard cat_tripod_min: 0.463 -> 0.453 (R 0.028) -> TIE
- anchored drift: FAIL — drifted below the anchor on block F

>>> ENTRY D08

### experiment X03 — C1 s3 — ok — 2026-09-21T20:41:14

- recipe `241c786f0905` base `43dce3047225` chain `curriculum` seed 3
- stages ['X03:c1', 'X03:c2', 'X03:c3', 'X03:c4', 'X03:c5', 'X03:c6']
- screen: completion 0.827, tripod_dir 0.453, track tail 0.635
- replay: none

>>> ENTRY X03

### X04:c3 — C1b s3 (candidate) — 2026-09-21T21:07:14

- recipe `e6d6786d1394` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2', 'KRABBY_OMNI_SLOTS': '0.15:0.65:0.2:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_20-41-25_seed3_X04_c3_A15pB/model_2997.pt` | resume `model_1998.pt` | 1000 its | wall 0.43 h
- smoke fail@2k 0.400 fail@end 0.400 coll@2k 0.000 ep_len@2k 1579.020
- training translation floor: track_ratio_mean (last 500 its) 0.638 (gate floor 0.6)
- exposure (ring): reach_edge 0.528 | reach_obst 0.404 | field_frac 0.214 (steps 398.273) | goals_passed 0.716
- terrain-promotion telemetry: track_ratio_mean 0.644 (move rows only 0.644) | heading_err_rms_mean 0.142 | block_steps_mean 85.061 | r_max_mean 2.316
- failure share flat 0.371 | obst 0.361 | campaign-wide 0.434
- slot fractions (logged): stand 0.143 | move 0.522 | turn 0.180 | move_turn 0.000 | rsi_frac_actual 0.216 | terrain_levels 0.973 | mean ep len 1556.378 | prints 1000
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.65:0.2:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: no floor at this stage

>>> ENTRY X04:c3

### X04:c4 — C1b s3 (candidate) — 2026-09-21T21:57:45

- recipe `e6d6786d1394` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.22,side_l:0.14,side_r:0.14,back:0.1,turn:0.15,fwd_turn:0.05:0.3,side_l_turn:0.025:0.3,side_r_turn:0.025:0.3', 'KRABBY_OMNI_SLOTS': '0.15:0.6:0.15:0.1', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_21-07-25_seed3_X04_c4_A15pB/model_4496.pt` | resume `model_2997.pt` | 1500 its | wall 0.70 h
- smoke fail@2k 0.355 fail@end 0.355 coll@2k 0.000 ep_len@2k 1647.721
- training translation floor: track_ratio_mean (last 500 its) 0.652 (gate floor 0.6)
- exposure (ring): reach_edge 0.594 | reach_obst 0.453 | field_frac 0.218 (steps 409.409) | goals_passed 0.799
- terrain-promotion telemetry: track_ratio_mean 0.649 (move rows only 0.650) | heading_err_rms_mean 0.167 | block_steps_mean 95.178 | r_max_mean 2.533
- failure share flat 0.336 | obst 0.368 | campaign-wide 0.359
- slot fractions (logged): stand 0.143 | move 0.546 | turn 0.105 | move_turn 0.061 | rsi_frac_actual 0.204 | terrain_levels 0.973 | mean ep len 1615.080 | prints 1500
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, turn; watch move_turn (reduced demand)
- suite stand: n 100 surv 0.980 drift 0.111 [decisive]
- suite fwd: n 100 surv 0.770 ratio 0.704 tripod 0.521 [decisive]
- suite side: n 200 surv 0.930 ratio 0.448 tripod 0.412 (l: surv 0.950 ratio 0.444 tripod 0.407; r: surv 0.910 ratio 0.452 tripod 0.414) [decisive]
- suite back: n 100 surv 0.740 ratio 0.708 tripod 0.518 [decisive]
- suite diag: n 100 surv 0.750 ratio 0.577 tripod 0.466 [WATCH: untrained]
- suite turn: n 200 surv 0.915 closed 0.181 progress 0.023 (l: surv 0.930 closed 0.197 progress 0.027; r: surv 0.900 closed 0.160 progress 0.021) [decisive]
- suite move_turn: n 200 surv 0.330 closed 0.047 progress 0.009 ratio 0.433 (l: surv 0.360 closed 0.045 progress 0.009 ratio 0.454; r: surv 0.300 closed 0.063 progress 0.010 ratio 0.419) [WATCH: reduced demand]
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.22,side_l:0.14,side_r:0.14,back:0.1,turn:0.15,fwd_turn:0.05:0.3,side_l_turn:0.025:0.3,side_r_turn:0.025:0.3 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.6:0.15:0.1 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c4: the incumbent's trace predates the suite (hold-keyed) -- this run re-seeds it by category (7 categories recorded)
- floor PASS: category survival on suite (one-sided 99 % band): stand 0.980 (bound 1.013, n_env 100, prev >= 0.3); fwd 0.770 (bound 0.868, n_env 100, prev >= 0.3); side 0.930 (bound 0.989, n_env 100, prev >= 0.3); back 0.740 (bound 0.842, n_env 100, prev >= 0.3); turn 0.915 (bound 0.980, n_env 100, prev >= 0.3)

>>> ENTRY X04:c4

### X04:c5 — C1b s3 (candidate) — 2026-09-21T22:33:46

- recipe `e6d6786d1394` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07:0.3,side_l_turn:0.04:0.3,side_r_turn:0.04:0.3', 'KRABBY_OMNI_SLOTS': '0.15:0.6:0.1:0.15', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_21-57-56_seed3_X04_c5_A15pB/model_5995.pt` | resume `model_4496.pt` | 1500 its | wall 0.60 h
- smoke fail@2k 0.252 fail@end 0.252 coll@2k 0.000 ep_len@2k 1743.695
- training translation floor: track_ratio_mean (last 500 its) 0.649 (gate floor 0.6)
- exposure (ring): reach_edge 0.580 | reach_obst 0.461 | field_frac 0.215 (steps 405.413) | goals_passed 0.797
- terrain-promotion telemetry: track_ratio_mean 0.638 (move rows only 0.642) | heading_err_rms_mean 0.173 | block_steps_mean 102.391 | r_max_mean 2.528
- failure share flat 0.260 | obst 0.327 | campaign-wide 0.248
- slot fractions (logged): stand 0.142 | move 0.550 | turn 0.130 | move_turn 0.086 | rsi_frac_actual 0.211 | terrain_levels 0.973 | mean ep len 1758.447 | prints 1500
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07:0.3,side_l_turn:0.04:0.3,side_r_turn:0.04:0.3 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.6:0.1:0.15 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: no floor at this stage

>>> ENTRY X04:c5

### X04:c6 — C1b s3 (candidate) — 2026-09-21T23:29:17

- recipe `e6d6786d1394` on chain `curriculum`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06:0.3,side_l_turn:0.035:0.3,side_r_turn:0.035:0.3,omni_turn:0.07:0.3', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-21_22-33-56_seed3_X04_c6_A15pB/model_7994.pt` | resume `model_5995.pt` | 2000 its | wall 0.80 h
- smoke fail@2k 0.235 fail@end 0.235 coll@2k 0.000 ep_len@2k 1800.760
- training translation floor: track_ratio_mean (last 500 its) 0.631 (gate floor 0.6)
- exposure (ring): reach_edge 0.603 | reach_obst 0.513 | field_frac 0.216 (steps 417.260) | goals_passed 0.828
- terrain-promotion telemetry: track_ratio_mean 0.636 (move rows only 0.641) | heading_err_rms_mean 0.181 | block_steps_mean 116.840 | r_max_mean 2.607
- failure share flat 0.242 | obst 0.279 | campaign-wide 0.230
- slot fractions (logged): stand 0.084 | move 0.556 | turn 0.052 | move_turn 0.227 | rsi_frac_actual 0.195 | terrain_levels 0.973 | mean ep len 1808.624 | prints 2000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn; watch move_turn (reduced demand)
- suite stand: n 100 surv 1.000 drift 0.097 [decisive]
- suite fwd: n 100 surv 0.800 ratio 0.690 tripod 0.551 [decisive]
- suite side: n 200 surv 0.955 ratio 0.490 tripod 0.474 (l: surv 0.920 ratio 0.489 tripod 0.464; r: surv 0.990 ratio 0.493 tripod 0.485) [decisive]
- suite back: n 100 surv 0.890 ratio 0.726 tripod 0.567 [decisive]
- suite diag: n 100 surv 0.850 ratio 0.613 tripod 0.496 [decisive]
- suite turn: n 200 surv 0.995 closed 0.171 progress 0.022 (l: surv 0.990 closed 0.151 progress 0.020; r: surv 1.000 closed 0.194 progress 0.025) [decisive]
- suite move_turn: n 200 surv 0.620 closed 0.062 progress 0.008 ratio 0.428 (l: surv 0.620 closed 0.059 progress 0.008 ratio 0.447; r: surv 0.620 closed 0.062 progress 0.010 ratio 0.423) [WATCH: reduced demand]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.389 (need >= 0.4; by hold: back 0.567, diag 0.496, fwd 0.551, lat_l 0.464, lat_r 0.485, move_turn 0.431, move_turn_r 0.389, settle 0.203, stand 0.570, turn_l90 0.607, turn_r90 0.609), completion 0.868 (need >= 0.7), yaw-progress rate turn_l90 0.020, turn_r90 0.025 rad/s (net turn_l90 0.019, turn_r90 0.026) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.489, diag 0.613, back 0.726, move_turn 0.447 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.631 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06:0.3,side_l_turn:0.035:0.3,side_r_turn:0.035:0.3,omni_turn:0.07:0.3 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c6 stand: survival 1.000 -> 1.000 held
- RETENTION c6 stand: drift_speed 0.099 -> 0.097 held
- RETENTION c6 fwd: survival 0.720 -> 0.800 held
- RETENTION c6 fwd: ratio 0.717 -> 0.690 held
- RETENTION c6 side: survival 0.980 -> 0.955 held
- RETENTION c6 side: ratio 0.437 -> 0.490 held
- RETENTION c6 back: survival 0.830 -> 0.890 held
- RETENTION c6 back: ratio 0.751 -> 0.726 held
- RETENTION c6 diag: survival 0.810 -> 0.850 held
- RETENTION c6 diag: ratio 0.594 -> 0.613 held
- RETENTION c6 turn: survival 0.990 -> 0.995 held
- RETENTION c6 turn: facing_closed 0.185 -> 0.171 held
- floor PASS: no floor at this stage

>>> ENTRY X04:c6

## D09 — C1b — REJECT (clear, decided) — 2026-09-21T23:29:17

- question: Was the curriculum rejected because of the infeasible move+turn demand? Same chain with a 0.09 rad/s cap on every *_turn type (0.3 x the recipe's ang_vel_max, still above the walking turn bound the ellipse leaves) -- a 70 % smaller demand on the rows that cannot be delivered, training distribution only.
- experiment `X04` recipe `e6d6786d1394` base `43dce3047225` control `X01`
- why: WORSE on block F
- block F (F): z -5.738 vs R 3.194 -> WORSE (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.171 (delta -0.247, R_eval 0.045, R_seed 0.122, z -5.451)
  - cat.turn.yaw_progress: 0.054 -> 0.022 (delta -0.032, R_eval 0.005, R_seed 0.020, z -6.025)
- block F_mt (F_mt): z None vs R 4.118 -> N/A (k=0, missing [])
- block T (T): z 0.950 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.ratio: 0.637 -> 0.690 (delta 0.053, R_eval 0.024, R_seed 0.026, z 2.173)
  - cat.side.ratio: 0.521 -> 0.490 (delta -0.031, R_eval 0.014, R_seed 0.058, z -2.213)
  - cat.back.ratio: 0.667 -> 0.726 (delta 0.059, R_eval 0.033, R_seed 0.006, z 1.803)
  - cat.diag.ratio: 0.567 -> 0.613 (delta 0.045, R_eval 0.022, R_seed 0.033, z 2.038)
- guard cat.stand.survival: 1.000 -> 1.000 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.850 -> 0.800 (R 0.130) -> TIE
- guard cat.side.survival: 0.990 -> 0.955 (R 0.051) -> TIE
- guard cat.back.survival: 0.900 -> 0.890 (R 0.120) -> TIE
- guard cat.diag.survival: 0.760 -> 0.850 (R 0.230) -> TIE
- guard cat.turn.survival: 0.995 -> 0.995 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.620 (R 0.114) -> TIE
- guard cat_tripod_min: 0.463 -> 0.474 (R 0.028) -> TIE
- anchored drift: FAIL — drifted below the anchor on block F

>>> ENTRY D09

### experiment X04 — C1b s3 — ok — 2026-09-21T23:29:17

- recipe `e6d6786d1394` base `43dce3047225` chain `curriculum` seed 3
- stages ['X04:c1', 'X04:c2', 'X04:c3', 'X04:c4', 'X04:c5', 'X04:c6']
- screen: completion 0.868, tripod_dir 0.464, track tail 0.631
- replay: none

>>> ENTRY X04

### X05:1c — C2 s3 (candidate) — 2026-09-22T02:36:51

- recipe `27333979fd03` on chain `scratch_1c`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_YAW_PROGRESS_W': '3.0'}`
- status **ok** | checkpoint `2026-09-21_23-29-27_seed3_X05_1c_A15pB_c/model_7999.pt` | resume `scratch (--from-scratch)` | 8000 its | wall 3.00 h
- smoke fail@2k 0.587 fail@end 0.493 coll@2k 0.000 ep_len@2k 1347.483
- training translation floor: track_ratio_mean (last 500 its) 0.627 (gate floor 0.6)
- exposure (ring): reach_edge 0.414 | reach_obst 0.296 | field_frac 0.122 (steps 227.571) | goals_passed 0.549
- terrain-promotion telemetry: track_ratio_mean 0.633 (move rows only 0.636) | heading_err_rms_mean 0.145 | block_steps_mean 58.830 | r_max_mean 2.074
- failure share flat 0.475 | obst 0.522 | campaign-wide 0.497
- slot fractions (logged): stand 0.081 | move 0.449 | turn 0.045 | move_turn 0.177 | rsi_frac_actual 0.199 | terrain_levels 0.973 | mean ep len 1520.141 | prints 7600
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 0.990 drift 0.082 [decisive]
- suite fwd: n 100 surv 0.940 ratio 0.677 tripod 0.573 [decisive]
- suite side: n 200 surv 0.965 ratio 0.463 tripod 0.489 (l: surv 0.950 ratio 0.465 tripod 0.490; r: surv 0.980 ratio 0.460 tripod 0.484) [decisive]
- suite back: n 100 surv 0.890 ratio 0.691 tripod 0.559 [decisive]
- suite diag: n 100 surv 0.830 ratio 0.558 tripod 0.472 [decisive]
- suite turn: n 200 surv 0.970 closed 0.748 progress 0.097 (l: surv 0.980 closed 0.717 progress 0.094; r: surv 0.960 closed 0.786 progress 0.102) [decisive]
- suite move_turn: n 200 surv 0.120 closed 0.147 progress 0.038 ratio 0.417 (l: surv 0.140 closed 0.126 progress 0.038 ratio 0.406; r: surv 0.100 closed 0.155 progress 0.043 ratio 0.429) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.357 (need >= 0.4; by hold: back 0.559, diag 0.472, fwd 0.573, lat_l 0.490, lat_r 0.484, move_turn 0.357, move_turn_r 0.363, settle 0.498, stand 0.604, turn_l90 0.489, turn_r90 0.506), completion 0.776 (need >= 0.7), yaw-progress rate turn_l90 0.094, turn_r90 0.102 rad/s (net turn_l90 0.094, turn_r90 0.102) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.465, diag 0.558, back 0.691, move_turn 0.406 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.627 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_YAW_PROGRESS_W=3.0 in params/env.yaml
- floor PASS: dead_walker floor: track_ratio_mean 0.579 over its 800-1000 (need >= 0.422)

>>> ENTRY X05:1c

## D10 — C2 — REJECT (clear, decided) — 2026-09-22T02:36:51

- question: Price (mechanism 1): the reachable gain from turning at the plant's 0.08 rad/s is 0.206/s against a 1.638/s translation stake. reward_yaw_progress at 3.0 raises the reachable prize to 0.366/s without paying a robot that never turns (the even track_ang_vel_z_exp kernel does that and is not touched here).
- experiment `X05` recipe `27333979fd03` base `43dce3047225` control `X01`
- why: WORSE on guard cat.move_turn.survival
- block F (F): z 7.728 vs R 3.194 -> BETTER (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.748 (delta 0.329, R_eval 0.045, R_seed 0.122, z 7.258)
  - cat.turn.yaw_progress: 0.054 -> 0.097 (delta 0.043, R_eval 0.005, R_seed 0.020, z 8.198)
- block F_mt (F_mt): z 4.344 vs R 4.118 -> BETTER (k=2, missing [])
  - cat.move_turn.facing_closed: 0.050 -> 0.147 (delta 0.097, R_eval 0.044, R_seed 0.148, z 2.231)
  - cat.move_turn.yaw_progress: 0.008 -> 0.038 (delta 0.030, R_eval 0.005, R_seed 0.023, z 6.456)
- block T (T): z -0.560 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.ratio: 0.637 -> 0.677 (delta 0.039, R_eval 0.024, R_seed 0.026, z 1.614)
  - cat.side.ratio: 0.521 -> 0.463 (delta -0.058, R_eval 0.014, R_seed 0.058, z -4.149)
  - cat.back.ratio: 0.667 -> 0.691 (delta 0.024, R_eval 0.033, R_seed 0.006, z 0.720)
  - cat.diag.ratio: 0.567 -> 0.558 (delta -0.009, R_eval 0.022, R_seed 0.033, z -0.423)
- guard cat.stand.survival: 1.000 -> 0.990 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.850 -> 0.940 (R 0.130) -> TIE
- guard cat.side.survival: 0.990 -> 0.965 (R 0.051) -> TIE
- guard cat.back.survival: 0.900 -> 0.890 (R 0.120) -> TIE
- guard cat.diag.survival: 0.760 -> 0.830 (R 0.230) -> TIE
- guard cat.turn.survival: 0.995 -> 0.970 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.120 (R 0.111) -> WORSE
- guard cat.move_turn.ratio: 0.467 -> 0.417 (R 0.058) -> TIE
- guard cat_tripod_min: 0.463 -> 0.472 (R 0.028) -> TIE
- anchored drift: FAIL — drifted below the anchor on guard cat.move_turn.survival

>>> ENTRY D10

### experiment X05 — C2 s3 — ok — 2026-09-22T02:36:51

- recipe `27333979fd03` base `43dce3047225` chain `scratch_1c` seed 3
- stages ['X05:1c']
- screen: completion 0.776, tripod_dir 0.472, track tail 0.627
- replay: ok

>>> ENTRY X05

### X06:1c — C3a s3 (candidate) — 2026-09-22T05:52:32

- recipe `bc05b9ce85aa` on chain `scratch_1c`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_ANG_VEL_MAX': '0.21', 'KRABBY_OMNI_CLOCK_TURN_R': '1.72'}`
- status **ok** | checkpoint `2026-09-22_02-37-01_seed3_X06_1c_A15pB/model_7999.pt` | resume `scratch (--from-scratch)` | 8000 its | wall 3.14 h
- smoke fail@2k 0.342 fail@end 0.225 coll@2k 0.000 ep_len@2k 1681.934
- training translation floor: track_ratio_mean (last 500 its) 0.620 (gate floor 0.6)
- exposure (ring): reach_edge 0.539 | reach_obst 0.473 | field_frac 0.168 (steps 327.817) | goals_passed 0.696
- terrain-promotion telemetry: track_ratio_mean 0.617 (move rows only 0.623) | heading_err_rms_mean 0.175 | block_steps_mean 91.604 | r_max_mean 2.303
- failure share flat 0.199 | obst 0.223 | campaign-wide 0.210
- slot fractions (logged): stand 0.122 | move 0.529 | turn 0.114 | move_turn 0.184 | rsi_frac_actual 0.220 | terrain_levels 0.973 | mean ep len 1889.739 | prints 8000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 1.000 drift 0.095 [decisive]
- suite fwd: n 100 surv 1.000 ratio 0.655 tripod 0.623 [decisive]
- suite side: n 200 surv 0.995 ratio 0.505 tripod 0.482 (l: surv 1.000 ratio 0.501 tripod 0.482; r: surv 0.990 ratio 0.507 tripod 0.482) [decisive]
- suite back: n 100 surv 1.000 ratio 0.656 tripod 0.616 [decisive]
- suite diag: n 100 surv 0.940 ratio 0.619 tripod 0.519 [decisive]
- suite turn: n 200 surv 1.000 closed 0.427 progress 0.056 (l: surv 1.000 closed 0.412 progress 0.055; r: surv 1.000 closed 0.441 progress 0.056) [decisive]
- suite move_turn: n 200 surv 0.980 closed 0.183 progress 0.024 ratio 0.491 (l: surv 0.980 closed 0.200 progress 0.025 ratio 0.493; r: surv 0.980 closed 0.172 progress 0.022 ratio 0.487) [decisive]
- WATCH gate_1c: PASS -- formation gate passed — walking-hold tripod 0.482 (by hold: back 0.616, diag 0.519, fwd 0.623, lat_l 0.482, lat_r 0.482, move_turn 0.604, move_turn_r 0.605, settle 0.562, stand 0.664, turn_l90 0.710, turn_r90 0.723), completion 0.989, yaw-progress rate turn_l90 0.055, turn_r90 0.056 rad/s (net turn_l90 0.055, turn_r90 0.057), per-direction speed_ratio lat_l 0.501, diag 0.619, back 0.656, move_turn 0.493 on slow__omni, training track_ratio_mean 0.620 (need >= 0.6 over the last 500 its)
- overlay PASS: overlay KRABBY_OMNI_ANG_VEL_MAX=0.21 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CLOCK_TURN_R=1.72 in params/env.yaml
- floor PASS: dead_walker floor: track_ratio_mean 0.514 over its 800-1000 (need >= 0.422)

>>> ENTRY X06:1c

## D11 — C3a — ADOPT (uncertain, speculative) — 2026-09-22T05:52:33

- question: Kinematics (mechanism 2): ang_vel_max 0.3 is ~2x the plant's estimated 0.15-0.18 rad/s turn ceiling. 0.21 with a CADENCE-PRESERVING radius (1.72 x 0.21 = 0.361 m/s, the shipped 1.2 x 0.3 = 0.36) also cuts the angular kernel's marginal turn incentive by ~36 %, so C2 belongs first. ABSOLUTE UNITS: the cap is the denominator of every ratio, so this candidate is scored in m/s and rad/s. The clip stays 0.2, leaving the P-control's linear region 0.133-0.14 rad (near bang-bang) -- C3b is the paired variant that also moves the clip.
- experiment `X06` recipe `bc05b9ce85aa` base `43dce3047225` control `X01`
- why: all TIE -- sign(Σ z_b/R_b) = +1.196
- block F (F_abs): z 0.288 vs R 3.256 -> TIE (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.427 (delta 0.009, R_eval 0.045, R_seed 0.122, z 0.189)
  - cat.turn.net_yaw: 0.054 -> 0.056 (delta 0.002, R_eval 0.005, R_seed 0.020, z 0.387)
- block F_mt (F_mt_abs): z 3.383 vs R 4.368 -> TIE (k=2, missing [])
  - cat.move_turn.facing_closed: 0.050 -> 0.183 (delta 0.134, R_eval 0.044, R_seed 0.148, z 3.061)
  - cat.move_turn.net_yaw: 0.009 -> 0.025 (delta 0.016, R_eval 0.004, R_seed 0.023, z 3.705)
- block T (T_abs): z 0.377 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.achieved_speed: 0.159 -> 0.164 (delta 0.004, R_eval 0.006, R_seed 0.007, z 0.721)
  - cat.side.achieved_speed: 0.115 -> 0.111 (delta -0.004, R_eval 0.003, R_seed 0.013, z -1.175)
  - cat.back.achieved_speed: 0.147 -> 0.144 (delta -0.003, R_eval 0.007, R_seed 0.001, z -0.349)
  - cat.diag.achieved_speed: 0.142 -> 0.155 (delta 0.013, R_eval 0.006, R_seed 0.008, z 2.310)
- guard cat.stand.survival: 1.000 -> 1.000 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.850 -> 1.000 (R 0.130) -> TIE
- guard cat.side.survival: 0.990 -> 0.995 (R 0.051) -> TIE
- guard cat.back.survival: 0.900 -> 1.000 (R 0.120) -> TIE
- guard cat.diag.survival: 0.760 -> 0.940 (R 0.230) -> TIE
- guard cat.turn.survival: 0.995 -> 1.000 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.980 (R 0.105) -> TIE
- guard cat.move_turn.achieved_speed: 0.103 -> 0.108 (R 0.013) -> TIE
- guard cat_tripod_min: 0.463 -> 0.482 (R 0.028) -> TIE
- anchored drift: OK — no block or guard below the anchor

>>> ENTRY D11

### experiment X06 — C3a s3 — ok — 2026-09-22T05:52:33

- recipe `bc05b9ce85aa` base `43dce3047225` chain `scratch_1c` seed 3
- stages ['X06:1c']
- screen: completion 0.989, tripod_dir 0.482, track tail 0.620
- replay: none

>>> ENTRY X06

### X07:1c — C3a s2 (seed2) — 2026-09-22T09:10:18

- recipe `bc05b9ce85aa` on chain `scratch_1c`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_ANG_VEL_MAX': '0.21', 'KRABBY_OMNI_CLOCK_TURN_R': '1.72'}`
- status **ok** | checkpoint `2026-09-22_08-16-57_seed2_X07_1c_A15pB_c/model_7999.pt` | resume `scratch (--from-scratch)` | 8000 its | wall 0.77 h
- smoke fail@2k 0.168 fail@end 0.168 coll@2k 0.000 ep_len@2k 1855.436
- training translation floor: track_ratio_mean (last 500 its) 0.582 (gate floor 0.6)
- exposure (ring): reach_edge 0.542 | reach_obst 0.559 | field_frac 0.177 (steps 345.274) | goals_passed 0.730
- terrain-promotion telemetry: track_ratio_mean 0.584 (move rows only 0.589) | heading_err_rms_mean 0.182 | block_steps_mean 111.713 | r_max_mean 2.258
- failure share flat 0.156 | obst 0.195 | campaign-wide 0.137
- slot fractions (logged): stand 0.132 | move 0.538 | turn 0.081 | move_turn 0.140 | rsi_frac_actual 0.213 | terrain_levels 1.027 | mean ep len 1858.862 | prints 1900
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 1.000 drift 0.083 [decisive]
- suite fwd: n 100 surv 1.000 ratio 0.596 tripod 0.597 [decisive]
- suite side: n 200 surv 0.990 ratio 0.473 tripod 0.490 (l: surv 0.980 ratio 0.467 tripod 0.484; r: surv 1.000 ratio 0.478 tripod 0.492) [decisive]
- suite back: n 100 surv 1.000 ratio 0.604 tripod 0.601 [decisive]
- suite diag: n 100 surv 0.990 ratio 0.564 tripod 0.536 [decisive]
- suite turn: n 200 surv 1.000 closed 0.285 progress 0.037 (l: surv 1.000 closed 0.245 progress 0.033; r: surv 1.000 closed 0.341 progress 0.045) [decisive]
- suite move_turn: n 200 surv 0.995 closed 0.164 progress 0.021 ratio 0.440 (l: surv 1.000 closed 0.149 progress 0.019 ratio 0.438; r: surv 0.990 closed 0.185 progress 0.024 ratio 0.440) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.484 (need >= 0.4; by hold: back 0.601, diag 0.536, fwd 0.597, lat_l 0.484, lat_r 0.492, move_turn 0.601, move_turn_r 0.597, settle 0.682, stand 0.701, turn_l90 0.737, turn_r90 0.730), completion 0.996 (need >= 0.7), yaw-progress rate turn_l90 0.033, turn_r90 0.045 rad/s (net turn_l90 0.034, turn_r90 0.045) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.467, diag 0.564, back 0.604, move_turn 0.438 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.582 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_OMNI_ANG_VEL_MAX=0.21 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CLOCK_TURN_R=1.72 in params/env.yaml
- floor PASS: dead_walker floor: track_ratio_mean 0.597 over its 800-1000 (need >= 0.422)

>>> ENTRY X07:1c

## D11 — C3a — ADOPT (disputed, overruled) — 2026-09-22T09:10:18

- question: Kinematics (mechanism 2): ang_vel_max 0.3 is ~2x the plant's estimated 0.15-0.18 rad/s turn ceiling. 0.21 with a CADENCE-PRESERVING radius (1.72 x 0.21 = 0.361 m/s, the shipped 1.2 x 0.3 = 0.36) also cuts the angular kernel's marginal turn incentive by ~36 %, so C2 belongs first. ABSOLUTE UNITS: the cap is the denominator of every ratio, so this candidate is scored in m/s and rad/s. The clip stays 0.2, leaving the P-control's linear region 0.133-0.14 rad (near bang-bang) -- C3b is the paired variant that also moves the clip.
- experiment `X06` recipe `bc05b9ce85aa` base `43dce3047225` control `X01`
- why: the two seeds disagree in sign(Σ z_b/R_b) (s3 +1.196, s2 -3.531) -> the incumbent stands
- block F (F_abs): z -3.019 vs R 3.256 -> TIE (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.427 (delta -0.123, R_eval 0.045, R_seed 0.122, z -2.721)
  - cat.turn.net_yaw: 0.054 -> 0.056 (delta -0.017, R_eval 0.005, R_seed 0.020, z -3.318)
- block F_mt (F_mt_abs): z 0.897 vs R 4.368 -> TIE (k=2, missing [])
  - cat.move_turn.facing_closed: 0.050 -> 0.183 (delta 0.050, R_eval 0.044, R_seed 0.148, z 1.151)
  - cat.move_turn.net_yaw: 0.009 -> 0.025 (delta 0.003, R_eval 0.004, R_seed 0.023, z 0.644)
- block T (T_abs): z -0.503 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.achieved_speed: 0.159 -> 0.164 (delta -0.006, R_eval 0.006, R_seed 0.007, z -1.040)
  - cat.side.achieved_speed: 0.115 -> 0.111 (delta -0.001, R_eval 0.003, R_seed 0.013, z -0.257)
  - cat.back.achieved_speed: 0.147 -> 0.144 (delta -0.008, R_eval 0.007, R_seed 0.001, z -1.045)
  - cat.diag.achieved_speed: 0.142 -> 0.155 (delta 0.002, R_eval 0.006, R_seed 0.008, z 0.329)
- guard cat.stand.survival: 1.000 -> 1.000 (R 0.051) -> TIE
- guard cat.fwd.survival: 0.850 -> 1.000 (R 0.155) -> TIE
- guard cat.side.survival: 0.990 -> 0.995 (R 0.036) -> TIE
- guard cat.back.survival: 0.900 -> 1.000 (R 0.098) -> TIE
- guard cat.diag.survival: 0.760 -> 0.940 (R 0.244) -> TIE
- guard cat.turn.survival: 0.995 -> 1.000 (R 0.082) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.980 (R 0.095) -> TIE
- guard cat.move_turn.achieved_speed: 0.103 -> 0.108 (R 0.014) -> TIE
- guard cat_tripod_min: 0.463 -> 0.482 (R 0.030) -> TIE
- anchored drift: OK — no block or guard below the anchor

>>> ENTRY D11

### experiment X07 — C3a s2 — ok — 2026-09-22T09:10:18

- recipe `bc05b9ce85aa` base `43dce3047225` chain `scratch_1c` seed 2
- stages ['X07:1c']
- screen: completion 0.996, tripod_dir 0.484, track tail 0.582
- replay: none

>>> ENTRY X07

### X08:t3 — C1d s3 (candidate) — 2026-09-22T10:31:51

- recipe `fa03ac033e7c` on chain `curriculum_turnfirst`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2', 'KRABBY_OMNI_SLOTS': '0.15:0.65:0.2:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_09-10-29_seed3_X08_t3_A15pB/model_2999.pt` | resume `scratch (--from-scratch)` | 3000 its | wall 1.23 h
- smoke fail@2k 0.253 fail@end 0.194 coll@2k 0.000 ep_len@2k 1769.851
- training translation floor: track_ratio_mean (last 500 its) 0.569 (gate floor 0.6)
- exposure (ring): reach_edge 0.486 | reach_obst 0.397 | field_frac 0.154 (steps 296.979) | goals_passed 0.610
- terrain-promotion telemetry: track_ratio_mean 0.571 (move rows only 0.571) | heading_err_rms_mean 0.138 | block_steps_mean 71.853 | r_max_mean 2.244
- failure share flat 0.193 | obst 0.216 | campaign-wide 0.200
- slot fractions (logged): stand 0.110 | move 0.593 | turn 0.180 | move_turn 0.000 | rsi_frac_actual 0.224 | terrain_levels 0.973 | mean ep len 1840.378 | prints 3000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, turn
- suite stand: n 100 surv 0.990 drift 0.105 [decisive]
- suite fwd: n 100 surv 0.730 ratio 0.558 tripod 0.501 [decisive]
- suite side: n 200 surv 0.920 ratio 0.478 tripod 0.435 (l: surv 0.930 ratio 0.478 tripod 0.438; r: surv 0.910 ratio 0.479 tripod 0.434) [decisive]
- suite back: n 100 surv 0.780 ratio 0.524 tripod 0.514 [decisive]
- suite diag: n 100 surv 0.660 ratio 0.521 tripod 0.407 [WATCH: untrained]
- suite turn: n 200 surv 0.965 closed 0.536 progress 0.072 (l: surv 0.950 closed 0.504 progress 0.067; r: surv 0.980 closed 0.594 progress 0.077) [decisive]
- suite move_turn: n 200 surv 0.665 closed 0.174 progress 0.026 ratio 0.430 (l: surv 0.570 closed 0.116 progress 0.019 ratio 0.436; r: surv 0.760 closed 0.221 progress 0.030 ratio 0.420) [WATCH: untrained]
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.65:0.2:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: category survival on suite (one-sided 99 % band): stand 0.990 (bound 1.013, n_env 100, new >= 0.1); fwd 0.730 (bound 0.833, n_env 100, new >= 0.1); side 0.920 (bound 0.983, n_env 100, new >= 0.1); back 0.780 (bound 0.876, n_env 100, new >= 0.1); turn 0.965 (bound 1.008, n_env 100, new >= 0.1)

>>> ENTRY X08:t3

### X08:c4 — C1d s3 (candidate) — 2026-09-22T11:21:55

- recipe `fa03ac033e7c` on chain `curriculum_turnfirst`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.22,side_l:0.14,side_r:0.14,back:0.1,turn:0.15,fwd_turn:0.05,side_l_turn:0.025,side_r_turn:0.025', 'KRABBY_OMNI_SLOTS': '0.15:0.6:0.15:0.1', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_10-32-02_seed3_X08_c4_A15pB/model_4498.pt` | resume `model_2999.pt` | 1500 its | wall 0.00 h
- smoke fail@2k 0.237 fail@end 0.237 coll@2k 0.000 ep_len@2k 1788.464
- training translation floor: track_ratio_mean (last 500 its) 0.601 (gate floor 0.6)
- exposure (ring): reach_edge 0.507 | reach_obst 0.392 | field_frac 0.179 (steps 338.856) | goals_passed 0.648
- terrain-promotion telemetry: track_ratio_mean 0.602 (move rows only 0.608) | heading_err_rms_mean 0.152 | block_steps_mean 78.951 | r_max_mean 2.444
- failure share flat 0.245 | obst 0.307 | campaign-wide 0.245
- slot fractions (logged): stand 0.116 | move 0.530 | turn 0.135 | move_turn 0.090 | rsi_frac_actual 0.194 | terrain_levels 0.973 | mean ep len 1775.095 | prints 1500
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, turn, move_turn
- suite stand: n 100 surv 0.990 drift 0.090 [decisive]
- suite fwd: n 100 surv 0.820 ratio 0.693 tripod 0.489 [decisive]
- suite side: n 200 surv 0.950 ratio 0.461 tripod 0.461 (l: surv 0.940 ratio 0.456 tripod 0.473; r: surv 0.960 ratio 0.470 tripod 0.451) [decisive]
- suite back: n 100 surv 0.850 ratio 0.685 tripod 0.535 [decisive]
- suite diag: n 100 surv 0.600 ratio 0.554 tripod 0.374 [WATCH: untrained]
- suite turn: n 200 surv 0.920 closed 0.585 progress 0.078 (l: surv 0.930 closed 0.570 progress 0.077; r: surv 0.910 closed 0.603 progress 0.081) [decisive]
- suite move_turn: n 200 surv 0.615 closed 0.128 progress 0.022 ratio 0.373 (l: surv 0.650 closed 0.133 progress 0.021 ratio 0.362; r: surv 0.580 closed 0.124 progress 0.023 ratio 0.378) [decisive]
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.22,side_l:0.14,side_r:0.14,back:0.1,turn:0.15,fwd_turn:0.05,side_l_turn:0.025,side_r_turn:0.025 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.6:0.15:0.1 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c4: no incumbent trace yet -- this run seeds it (7 categories recorded)
- floor PASS: category survival on suite (one-sided 99 % band): stand 0.990 (bound 1.013, n_env 100, prev >= 0.3); fwd 0.820 (bound 0.909, n_env 100, prev >= 0.3); side 0.950 (bound 1.001, n_env 100, prev >= 0.3); back 0.850 (bound 0.933, n_env 100, prev >= 0.3); turn 0.920 (bound 0.983, n_env 100, prev >= 0.3); move_turn 0.615 (bound 0.728, n_env 100, new >= 0.1)

>>> ENTRY X08:c4

### X08:c5 — C1d s3 (candidate) — 2026-09-22T11:57:56

- recipe `fa03ac033e7c` on chain `curriculum_turnfirst`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07,side_l_turn:0.04,side_r_turn:0.04', 'KRABBY_OMNI_SLOTS': '0.15:0.6:0.1:0.15', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_11-22-06_seed3_X08_c5_A15pB/model_5997.pt` | resume `model_4498.pt` | 1500 its | wall 0.60 h
- smoke fail@2k 0.274 fail@end 0.274 coll@2k 0.000 ep_len@2k 1749.575
- training translation floor: track_ratio_mean (last 500 its) 0.595 (gate floor 0.6)
- exposure (ring): reach_edge 0.528 | reach_obst 0.437 | field_frac 0.174 (steps 326.999) | goals_passed 0.678
- terrain-promotion telemetry: track_ratio_mean 0.589 (move rows only 0.597) | heading_err_rms_mean 0.150 | block_steps_mean 80.296 | r_max_mean 2.281
- failure share flat 0.261 | obst 0.312 | campaign-wide 0.285
- slot fractions (logged): stand 0.097 | move 0.569 | turn 0.096 | move_turn 0.109 | rsi_frac_actual 0.211 | terrain_levels 0.973 | mean ep len 1774.508 | prints 1500
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.15,side_l:0.1,side_r:0.1,back:0.1,omni:0.15,turn:0.1,fwd_turn:0.07,side_l_turn:0.04,side_r_turn:0.04 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.6:0.1:0.15 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: no floor at this stage

>>> ENTRY X08:c5

### X08:c6 — C1d s3 (candidate) — 2026-09-22T12:55:27

- recipe `fa03ac033e7c` on chain `curriculum_turnfirst`, base `43dce3047225`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_11-58-07_seed3_X08_c6_A15pB/model_7996.pt` | resume `model_5997.pt` | 2000 its | wall 0.83 h
- smoke fail@2k 0.344 fail@end 0.344 coll@2k 0.000 ep_len@2k 1696.288
- training translation floor: track_ratio_mean (last 500 its) 0.603 (gate floor 0.6)
- exposure (ring): reach_edge 0.504 | reach_obst 0.409 | field_frac 0.168 (steps 321.083) | goals_passed 0.654
- terrain-promotion telemetry: track_ratio_mean 0.611 (move rows only 0.615) | heading_err_rms_mean 0.158 | block_steps_mean 84.110 | r_max_mean 2.306
- failure share flat 0.367 | obst 0.333 | campaign-wide 0.312
- slot fractions (logged): stand 0.121 | move 0.527 | turn 0.150 | move_turn 0.076 | rsi_frac_actual 0.222 | terrain_levels 0.973 | mean ep len 1728.541 | prints 2000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 0.990 drift 0.083 [decisive]
- suite fwd: n 100 surv 0.920 ratio 0.748 tripod 0.576 [decisive]
- suite side: n 200 surv 0.975 ratio 0.430 tripod 0.476 (l: surv 0.970 ratio 0.433 tripod 0.475; r: surv 0.980 ratio 0.427 tripod 0.477) [decisive]
- suite back: n 100 surv 0.920 ratio 0.736 tripod 0.623 [decisive]
- suite diag: n 100 surv 0.790 ratio 0.527 tripod 0.396 [decisive]
- suite turn: n 200 surv 0.950 closed 0.618 progress 0.083 (l: surv 0.960 closed 0.620 progress 0.083; r: surv 0.940 closed 0.617 progress 0.083) [decisive]
- suite move_turn: n 200 surv 0.750 closed 0.235 progress 0.035 ratio 0.424 (l: surv 0.740 closed 0.265 progress 0.036 ratio 0.428; r: surv 0.760 closed 0.214 progress 0.033 ratio 0.419) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.396 (need >= 0.4; by hold: back 0.623, diag 0.396, fwd 0.576, lat_l 0.475, lat_r 0.477, move_turn 0.509, move_turn_r 0.493, settle 0.447, stand 0.587, turn_l90 0.525, turn_r90 0.546), completion 0.897 (need >= 0.7), yaw-progress rate turn_l90 0.083, turn_r90 0.083 rad/s (net turn_l90 0.083, turn_r90 0.082) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.433, diag 0.527, back 0.736, move_turn 0.428 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.603 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION c6: no incumbent trace yet -- this run seeds it (7 categories recorded)
- floor PASS: no floor at this stage

>>> ENTRY X08:c6

## D12 — C1d — REJECT (clear, decided) — 2026-09-22T12:55:27

- question: Does the curriculum's ORDER, not its content, cost turning? C1 and C1b lost in-place turning (facing_closed 0.42 -> 0.19 / 0.17) after 2000 iterations of turn-free walking (c1, c2). Same pools and economy with turning present from the first iteration: c3's pool from scratch for 3000 iterations, then c4-c6 unchanged -- 8000 iterations, equal compute (user 2026-09-22). Screened on the effective recipe like every other candidate.
- experiment `X08` recipe `fa03ac033e7c` base `43dce3047225` control `X01`
- why: WORSE on guard cat_tripod_min
- block F (F): z 4.941 vs R 3.194 -> BETTER (k=2, missing [])
  - cat.turn.facing_closed: 0.419 -> 0.618 (delta 0.200, R_eval 0.045, R_seed 0.122, z 4.403)
  - cat.turn.yaw_progress: 0.054 -> 0.083 (delta 0.029, R_eval 0.005, R_seed 0.020, z 5.478)
- block F_mt (F_mt): z 4.983 vs R 4.118 -> BETTER (k=2, missing [])
  - cat.move_turn.facing_closed: 0.050 -> 0.235 (delta 0.186, R_eval 0.044, R_seed 0.148, z 4.255)
  - cat.move_turn.yaw_progress: 0.008 -> 0.035 (delta 0.027, R_eval 0.005, R_seed 0.023, z 5.712)
- block T (T): z -0.429 vs R 1.131 -> TIE (k=4, missing [])
  - cat.fwd.ratio: 0.637 -> 0.748 (delta 0.110, R_eval 0.024, R_seed 0.026, z 4.542)
  - cat.side.ratio: 0.521 -> 0.430 (delta -0.092, R_eval 0.014, R_seed 0.058, z -6.564)
  - cat.back.ratio: 0.667 -> 0.736 (delta 0.069, R_eval 0.033, R_seed 0.006, z 2.098)
  - cat.diag.ratio: 0.567 -> 0.527 (delta -0.040, R_eval 0.022, R_seed 0.033, z -1.793)
- guard cat.stand.survival: 1.000 -> 0.990 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.850 -> 0.920 (R 0.130) -> TIE
- guard cat.side.survival: 0.990 -> 0.975 (R 0.051) -> TIE
- guard cat.back.survival: 0.900 -> 0.920 (R 0.120) -> TIE
- guard cat.diag.survival: 0.760 -> 0.790 (R 0.230) -> TIE
- guard cat.turn.survival: 0.995 -> 0.950 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.580 -> 0.750 (R 0.110) -> TIE
- guard cat.move_turn.ratio: 0.467 -> 0.424 (R 0.058) -> TIE
- guard cat_tripod_min: 0.463 -> 0.396 (R 0.028) -> WORSE
- anchored drift: FAIL — drifted below the anchor on guard cat_tripod_min

>>> ENTRY D12

### experiment X08 — C1d s3 — ok — 2026-09-22T12:55:27

- recipe `fa03ac033e7c` base `43dce3047225` chain `curriculum_turnfirst` seed 3
- stages ['X08:t3', 'X08:c4', 'X08:c5', 'X08:c6']
- screen: completion 0.897, tripod_dir 0.396, track tail 0.603
- replay: none

>>> ENTRY X08

### X09:t3 — C1e s3 (candidate) — 2026-09-22T16:54:47

- recipe `7a8086a9c734` on chain `curriculum_twostage`, base `fa03ac033e7c`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2', 'KRABBY_OMNI_SLOTS': '0.15:0.65:0.2:0', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_15-37-55_seed3_X09_t3_A15pB/model_2999.pt` | resume `scratch (--from-scratch)` | 3000 its | wall 1.13 h
- smoke fail@2k 0.367 fail@end 0.374 coll@2k 0.000 ep_len@2k 1626.268
- training translation floor: track_ratio_mean (last 500 its) 0.574 (gate floor 0.6)
- exposure (ring): reach_edge 0.428 | reach_obst 0.340 | field_frac 0.120 (steps 230.449) | goals_passed 0.510
- terrain-promotion telemetry: track_ratio_mean 0.581 (move rows only 0.581) | heading_err_rms_mean 0.152 | block_steps_mean 68.074 | r_max_mean 1.997
- failure share flat 0.305 | obst 0.331 | campaign-wide 0.394
- slot fractions (logged): stand 0.164 | move 0.487 | turn 0.176 | move_turn 0.000 | rsi_frac_actual 0.198 | terrain_levels 0.973 | mean ep len 1583.423 | prints 3000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, turn
- suite stand: n 100 surv 0.990 drift 0.097 [decisive]
- suite fwd: n 100 surv 0.900 ratio 0.638 tripod 0.577 [decisive]
- suite side: n 200 surv 0.965 ratio 0.402 tripod 0.478 (l: surv 0.950 ratio 0.398 tripod 0.493; r: surv 0.980 ratio 0.405 tripod 0.471) [decisive]
- suite back: n 100 surv 0.950 ratio 0.611 tripod 0.584 [decisive]
- suite diag: n 100 surv 0.850 ratio 0.505 tripod 0.405 [WATCH: untrained]
- suite turn: n 200 surv 0.990 closed 0.501 progress 0.066 (l: surv 0.980 closed 0.505 progress 0.066; r: surv 1.000 closed 0.494 progress 0.065) [decisive]
- suite move_turn: n 200 surv 0.945 closed 0.115 progress 0.015 ratio 0.503 (l: surv 0.930 closed 0.125 progress 0.018 ratio 0.476; r: surv 0.960 closed 0.097 progress 0.013 ratio 0.524) [WATCH: untrained]
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.25,side_l:0.16,side_r:0.16,back:0.08,turn:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.65:0.2:0 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- floor PASS: category survival on suite (one-sided 99 % band): stand 0.990 (bound 1.013, n_env 100, new >= 0.1); fwd 0.900 (bound 0.970, n_env 100, new >= 0.1); side 0.965 (bound 1.008, n_env 100, new >= 0.1); back 0.950 (bound 1.001, n_env 100, new >= 0.1); turn 0.990 (bound 1.013, n_env 100, new >= 0.1)

>>> ENTRY X09:t3

### X09:m2 — C1e s3 (candidate) — 2026-09-22T19:01:21

- recipe `7a8086a9c734` on chain `curriculum_twostage`, base `fa03ac033e7c`, code_sha `a617f5ee59d1`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_RSI_SOURCE': 'all', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2'}`
- status **ok** | checkpoint `2026-09-22_16-54-58_seed3_X09_m2_A15pB/model_7998.pt` | resume `model_2999.pt` | 5000 its | wall 1.97 h
- smoke fail@2k 0.425 fail@end 0.360 coll@2k 0.000 ep_len@2k 1586.092
- training translation floor: track_ratio_mean (last 500 its) 0.603 (gate floor 0.6)
- exposure (ring): reach_edge 0.480 | reach_obst 0.416 | field_frac 0.164 (steps 310.065) | goals_passed 0.621
- terrain-promotion telemetry: track_ratio_mean 0.606 (move rows only 0.610) | heading_err_rms_mean 0.167 | block_steps_mean 92.734 | r_max_mean 2.214
- failure share flat 0.387 | obst 0.368 | campaign-wide 0.347
- slot fractions (logged): stand 0.107 | move 0.449 | turn 0.055 | move_turn 0.185 | rsi_frac_actual 0.205 | terrain_levels 0.973 | mean ep len 1719.600 | prints 5000
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_flat_walk
- check PASS: exposure telemetry logged (Metrics/base_parkour/reach_obst_frac)
- check PASS: gait income telemetry logged (Episode_Reward/reward_clock_schedule)
- check PASS: mirror-symmetry loss active (Loss/symmetry or mirror)
- check PASS: terrain-promotion telemetry logged (Metrics/base_parkour/track_ratio_mean)
- check PASS: yaw-progress reward logged (Episode_Reward/reward_yaw_progress)
- check PASS: yaw-progress telemetry logged (Metrics/base_velocity/yaw_progress)
- check PASS: omni parkour class (OmniParkourEvent) in params/env.yaml
- check PASS: omni reset func (reset_root_state_ring) in params/env.yaml
- check PASS: omni command class (CrabHexOmniCommand) in params/env.yaml
- check PASS: omni obs func (CrabHexOmniParkourObservations) in params/env.yaml
- check PASS: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check PASS: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 0.960 drift 0.102 [decisive]
- suite fwd: n 100 surv 0.870 ratio 0.668 tripod 0.592 [decisive]
- suite side: n 200 surv 0.965 ratio 0.400 tripod 0.501 (l: surv 0.950 ratio 0.405 tripod 0.497; r: surv 0.980 ratio 0.398 tripod 0.502) [decisive]
- suite back: n 100 surv 0.810 ratio 0.633 tripod 0.568 [decisive]
- suite diag: n 100 surv 0.490 ratio 0.541 tripod 0.380 [decisive]
- suite turn: n 200 surv 0.995 closed 0.607 progress 0.079 (l: surv 1.000 closed 0.590 progress 0.078; r: surv 0.990 closed 0.612 progress 0.080) [decisive]
- suite move_turn: n 200 surv 0.900 closed 0.399 progress 0.053 ratio 0.556 (l: surv 0.880 closed 0.399 progress 0.054 ratio 0.553; r: surv 0.920 closed 0.399 progress 0.052 ratio 0.561) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.380 (need >= 0.4; by hold: back 0.568, diag 0.380, fwd 0.592, lat_l 0.497, lat_r 0.502, move_turn 0.556, move_turn_r 0.553, settle 0.509, stand 0.592, turn_l90 0.659, turn_r90 0.664), completion 0.885 (need >= 0.7), yaw-progress rate turn_l90 0.078, turn_r90 0.080 rad/s (net turn_l90 0.077, turn_r90 0.079) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.405, diag 0.541, back 0.633, move_turn 0.553 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.603 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_RSI_SOURCE=all in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- RETENTION m2: no incumbent trace yet -- this run seeds it (7 categories recorded)
- floor PASS: no floor at this stage

>>> ENTRY X09:m2

## D13 — C1e — REJECT (clear, decided) — 2026-09-22T19:01:21

- question: Is the turn-first curriculum's middle staging (c4 then c5 then c6) needed, or does a simpler two-stage curriculum do as well? Stage 1 = C1d's t3 verbatim (stand, fwd, side, back, turn from scratch, 3000 iterations); stage 2 = every combined form of movement at once (c6's pool: fwd_turn, side_l/r_turn, omni, omni_turn added together) for 5000 iterations -- 8000 iterations, equal compute (user 2026-09-22). Screened on the effective recipe (C1d adopted).
- experiment `X09` recipe `7a8086a9c734` base `fa03ac033e7c` control `X08`
- why: WORSE on block T, guard cat.diag.survival
- block F (F): z -0.499 vs R 3.194 -> TIE (k=2, missing [])
  - cat.turn.facing_closed: 0.618 -> 0.607 (delta -0.011, R_eval 0.045, R_seed 0.122, z -0.250)
  - cat.turn.yaw_progress: 0.083 -> 0.079 (delta -0.004, R_eval 0.005, R_seed 0.020, z -0.749)
- block F_mt (F_mt): z 3.821 vs R 4.118 -> TIE (k=2, missing [])
  - cat.move_turn.facing_closed: 0.235 -> 0.399 (delta 0.164, R_eval 0.044, R_seed 0.148, z 3.761)
  - cat.move_turn.yaw_progress: 0.035 -> 0.053 (delta 0.018, R_eval 0.005, R_seed 0.023, z 3.881)
- block T (T): z -1.980 vs R 1.131 -> WORSE (k=4, missing [])
  - cat.fwd.ratio: 0.748 -> 0.668 (delta -0.080, R_eval 0.024, R_seed 0.026, z -3.282)
  - cat.side.ratio: 0.430 -> 0.400 (delta -0.029, R_eval 0.014, R_seed 0.058, z -2.087)
  - cat.back.ratio: 0.736 -> 0.633 (delta -0.103, R_eval 0.033, R_seed 0.006, z -3.141)
  - cat.diag.ratio: 0.527 -> 0.541 (delta 0.013, R_eval 0.022, R_seed 0.033, z 0.589)
- guard cat.stand.survival: 0.990 -> 0.960 (R 0.072) -> TIE
- guard cat.fwd.survival: 0.920 -> 0.870 (R 0.130) -> TIE
- guard cat.side.survival: 0.975 -> 0.965 (R 0.051) -> TIE
- guard cat.back.survival: 0.920 -> 0.810 (R 0.120) -> TIE
- guard cat.diag.survival: 0.790 -> 0.490 (R 0.230) -> WORSE
- guard cat.turn.survival: 0.950 -> 0.995 (R 0.080) -> TIE
- guard cat.move_turn.survival: 0.750 -> 0.900 (R 0.105) -> TIE
- guard cat.move_turn.ratio: 0.424 -> 0.556 (R 0.058) -> TIE
- guard cat_tripod_min: 0.396 -> 0.380 (R 0.028) -> TIE
- anchored drift: FAIL — drifted below the anchor on block T, guard cat.diag.survival

>>> ENTRY D13

### experiment X09 — C1e s3 — ok — 2026-09-22T19:01:21

- recipe `7a8086a9c734` base `fa03ac033e7c` chain `curriculum_twostage` seed 3
- stages ['X09:t3', 'X09:m2']
- screen: completion 0.885, tripod_dir 0.380, track tail 0.603
- replay: none

>>> ENTRY X09

## Don't repeat (added 2026-12-14)

Added when the experiment records were brought in line with CONTRIBUTING.md; drawn from the records cited, no new analysis.

- Don't gate non-final curriculum stages on absolute survival floors (c2/c4 at 0.30): two identical c2 configurations scored 0.36 and 0.25 through `back`, so the floors gated on run noise; the per-category plan replaced them with per-category, band-tested floors under which neither the C1 nor the C1b rejection would have fired (CHARTER.md, Log "2026-09-19 20:14" and "2026-09-21 — PER-CATEGORY EVALUATION PLAN APPROVED").
- Don't read a multi-stage chain against single-window B0 as a pure curriculum effect while the PPO update counter is not restored on resume: every chain stage restarts the priv_reg ramp, a confound in every chain-vs-B0 comparison (PLAN_AMENDMENTS.md, item 37 FINDING and item 38).
- Don't assume same-seed from-scratch stages reproduce bit for bit: X09:t3 did not reproduce X08:t3, so X03:c1 == X04:c1 was not general (PLAN_AMENDMENTS.md, item 40).
