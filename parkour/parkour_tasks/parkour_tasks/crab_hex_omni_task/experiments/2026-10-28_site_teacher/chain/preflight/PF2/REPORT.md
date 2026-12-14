# Candidate ladder `PF2`

Plant **A15+B** (`assets/crab.usda (main)`), screen seed 19, confirm seed 16, 50 iterations per screen.

Driver: `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/tools/run_candidates.py` (overlays on the `KRABBY_OMNI_PHASE` presets; the ledger is `ledger.json`, the user's answers go through `ledger_cli.py`).

`code_sha` `794c4816a5191d87670f663fee2ed57ba31c7d54f1dcb74ce27bd5fe2a2df995` · `candidates.yaml` sha256 `576fc218be1230c9485966415dde4af7a1e9a6de21bcc80d152b0d3fdae465d9`

| rank | id | kind | chain | change | conditional |
|---|---|---|---|---|---|
| 0 | PF2_s1 | baseline | PF2_s1 | the incumbent recipe at equal compute | — |

### X01:s1 — ref:PF2_s1 s19 (reference) — 2026-10-29T17:43:36

- recipe `d0d93a7df1f2` on chain `PF2_s1`, base `d0d93a7df1f2`, code_sha `794c4816a519`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.2,fwd:0.2,side_l:0.2,side_r:0.2,back:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_SLOTS': '0.2:0.8:0:0', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '0', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_CRITIC_OBS': '1'}`
- status **ok** | checkpoint `2026-10-29_17-34-46_seed19_X01_s1_A15pB/model_49.pt` | resume `scratch (--from-scratch)` | 50 its | wall 0.03 h
- smoke fail@2k 0.027 fail@end 0.027 coll@2k 0.000 ep_len@2k 379.340
- training translation floor: track_ratio_mean (last 500 its) 0.163 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.000 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.204 (move rows only 0.204) | heading_err_rms_mean 0.045 | block_steps_mean 0.000 | r_max_mean 0.218
- failure share flat 0.087 | obst 0.213 | campaign-wide 0.060
- slot fractions (logged): stand 0.104 | move 0.360 | turn 0.000 | move_turn 0.000 | rsi_frac_actual 0.000 | terrain_levels 1.082 | mean ep len 654.751 | prints 50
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
- check FAIL: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back
- suite stand: n 100 surv 0.740 drift 0.077 [decisive]
- suite fwd: n 100 surv 0.000 ratio 0.630 tripod 0.302 [decisive]
- suite side: n 200 surv 0.700 ratio 0.029 tripod 0.526 (l: surv 0.680 ratio 0.064 tripod 0.528; r: surv 0.720 ratio -0.004 tripod 0.522) [decisive]
- suite back: n 100 surv 0.070 ratio 0.237 tripod 0.528 [decisive]
- suite diag: n 100 surv 0.040 ratio 0.366 tripod 0.363 [WATCH: untrained]
- suite turn: n 200 surv 0.415 closed 0.034 progress 0.008 (l: surv 0.290 closed 0.057 progress 0.013; r: surv 0.540 closed 0.032 progress 0.008) [WATCH: untrained]
- suite move_turn: n 200 surv 0.055 closed 0.002 progress 0.004 ratio 0.403 (l: surv 0.000 closed 0.016 progress 0.017 ratio 0.890; r: surv 0.110 closed -0.039 progress -0.013 ratio 0.317) [WATCH: untrained]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.302 (need >= 0.4; by hold: back 0.528, diag 0.363, fwd 0.302, lat_l 0.528, lat_r 0.522, move_turn 0.306, move_turn_r 0.413, settle 0.000, stand 0.113, turn_l90 0.472, turn_r90 0.532), completion 0.319 (need >= 0.7), yaw-progress rate turn_l90 0.013, turn_r90 0.008 rad/s (net turn_l90 0.011, turn_r90 0.007) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.064, diag 0.366, back 0.237, move_turn 0.890 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: lat_l, back) on slow__omni, training track_ratio_mean 0.163 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_ACTION_BOUND=1.1 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_LOSS=0.001 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_RAMP=0.0001:0.001:500 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_RATE_W=0 in params/env.yaml
- overlay PASS: overlay KRABBY_ENTROPY_COEF=0.0025 in params/agent.yaml
- overlay PASS: overlay KRABBY_INIT_STD=0.8 in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.2,fwd:0.2,side_l:0.2,side_r:0.2,back:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_MIRROR_IMAGES=fa in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_OBS_LAYOUT=v2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.2:0.8:0:0 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25 in params/env.yaml
- overlay PASS: overlay KRABBY_PPO_HAND_DIAG=1 in params/agent.yaml
- overlay PASS: overlay KRABBY_RSI_FRAC=0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRITIC_OBS=1 in params/env.yaml
- overlay PASS: overlay KRABBY_STD_PARAM=soft in params/agent.yaml
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_LOSS consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_RAMP consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND consumed
- overlay PASS: log: [KNOB] KRABBY_STD_PARAM consumed
- overlay PASS: log: [KNOB] KRABBY_INIT_STD consumed
- overlay PASS: log: [KNOB] KRABBY_PPO_HAND_DIAG consumed
- overlay PASS: log: no PPO-construction field dropped by the runner
- overlay PASS: log: Mean action_bound printed (the bound loss ran)
- floor PASS: no floor at this stage

>>> ENTRY X01:s1

### X02:c6x — ref:PF2_c6x s19 (reference) — 2026-10-29T17:50:15

- recipe `4d068a7e19f0` on chain `PF2_c6x`, base `4d068a7e19f0`, code_sha `794c4816a519`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '0', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_CRITIC_OBS': '1'}`
- status **ok** | checkpoint `2026-10-29_17-48-26_seed19_X02_c6x_A15pB/model_98.pt` | resume `model_49.pt` | 50 its | wall 0.03 h
- smoke fail@2k 0.528 fail@end 0.528 coll@2k 0.000 ep_len@2k 328.975
- training translation floor: track_ratio_mean (last 500 its) 0.344 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.000 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.366 (move rows only 0.369) | heading_err_rms_mean 0.146 | block_steps_mean 0.000 | r_max_mean 0.516
- failure share flat 0.821 | obst 0.830 | campaign-wide 0.800
- slot fractions (logged): stand 0.045 | move 0.145 | turn 0.015 | move_turn 0.038 | rsi_frac_actual 0.000 | terrain_levels 1.082 | mean ep len 483.725 | prints 50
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
- check FAIL: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- WATCH gate_1c: n/a (no slow row on this stage)
- overlay PASS: overlay KRABBY_ACTION_BOUND=1.1 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_LOSS=0.001 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_RAMP=0.0001:0.001:500 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_RATE_W=0 in params/env.yaml
- overlay PASS: overlay KRABBY_APEX_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_CLOCK_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_ENTROPY_COEF=0.0025 in params/agent.yaml
- overlay PASS: overlay KRABBY_INIT_STD=0.8 in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_CLOCK_HIDE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:0.6 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_MIRROR_IMAGES=fa in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_OBS_LAYOUT=v2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25 in params/env.yaml
- overlay PASS: overlay KRABBY_PPO_HAND_DIAG=1 in params/agent.yaml
- overlay PASS: overlay KRABBY_RSI_FRAC=0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRITIC_OBS=1 in params/env.yaml
- overlay PASS: overlay KRABBY_STD_PARAM=soft in params/agent.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_LOSS consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_RAMP consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND consumed
- overlay PASS: log: [KNOB] KRABBY_STD_PARAM consumed
- overlay PASS: log: [KNOB] KRABBY_INIT_STD consumed
- overlay PASS: log: [KNOB] KRABBY_PPO_HAND_DIAG consumed
- overlay PASS: log: no PPO-construction field dropped by the runner
- overlay PASS: log: Mean action_bound printed (the bound loss ran)
- floor PASS: no floor at this stage

>>> ENTRY X02:c6x

### X03:p2a — ref:PF2_p2a s19 (reference) — 2026-10-29T18:03:16

- recipe `8f8c9a3fa977` on chain `PF2_p2a`, base `8f8c9a3fa977`, code_sha `794c4816a519`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:1.2', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '-0.05', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_PHASEOUT': '', 'KRABBY_FLAT_TERRAIN_GEOM': 'site', 'KRABBY_FIELD_PAD_R': '1.7', 'KRABBY_FIELD_BLOCKS': '14:28', 'KRABBY_FIELD_KINDS': '0.4:0.4:0.2', 'KRABBY_FIELD_EDGES': 'wall', 'KRABBY_FLAT_TERRAIN_DIFF': '0.20:1.0', 'KRABBY_TERRAIN_PROMOTE': '0.7:0.4', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_PROMOTE': '1', 'KRABBY_SITE_CRASH_N': '50', 'KRABBY_SITE_VOID_W': '-1.0', 'KRABBY_SITE_BLOCKER_W': '-0.5', 'KRABBY_SITE_SLACK': '1', 'KRABBY_SITE_GROUND_COMBINE': 'multiply', 'KRABBY_SITE_FOOT_FRICTION': '0.25:1.25', 'KRABBY_SITE_FOOT_DYN_RATIO': '0.7:1.0', 'KRABBY_SITE_FOOT_RESTITUTION': '0:0.5', 'KRABBY_SITE_ACTION_DELAY': '0:2', 'KRABBY_SITE_PROP_NOISE': '1.0', 'KRABBY_SITE_ROD_SCALE': '0.8:1.2', 'KRABBY_SITE_CAM_SCALE': '0.8:1.2', 'KRABBY_SITE_SLACK_GEOM': 'corridor', 'KRABBY_SITE_PROMOTE_RULE': 'loc', 'KRABBY_SITE_LADDER': 'b4', 'KRABBY_SITE_CRITIC_OBS': '1'}`
- status **ok** | checkpoint `2026-10-29_17-52-26_seed19_X03_p2a_A15pB/model_147.pt` | resume `model_98.pt` | 50 its | wall 0.07 h
- smoke fail@2k 0.280 fail@end 0.280 coll@2k -0.011 ep_len@2k 382.493
- training translation floor: track_ratio_mean (last 500 its) 0.251 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.110 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.309 (move rows only 0.307) | heading_err_rms_mean 0.261 | block_steps_mean 39.145 | r_max_mean 0.484
- failure share flat 0.560 | obst 0.594 | campaign-wide 0.502
- slot fractions (logged): stand 0.025 | move 0.168 | turn 0.029 | move_turn 0.092 | rsi_frac_actual 0.000 | terrain_levels 0.718 | mean ep len 590.092 | prints 50
- slow canary (omni manifest): walking-hold tripod None (gated; by hold: n/a; episode None) | completion None | tracking None | falls None/None | pitch-fwd share None
- per-direction speed_ratio: fwd None / lat_l None / diag None / back None
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_teacher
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
- check FAIL: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check FAIL: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- suite trained categories: decisive stand, fwd, side, back, diag, turn, move_turn
- suite stand: n 100 surv 0.980 drift 0.071 [decisive]
- suite fwd: n 100 surv 0.000 ratio 0.824 tripod 0.041 [decisive]
- suite side: n 200 surv 0.380 ratio 0.160 tripod 0.127 (l: surv 0.610 ratio 0.182 tripod 0.147; r: surv 0.150 ratio 0.122 tripod 0.114) [decisive]
- suite back: n 100 surv 0.000 ratio 0.489 tripod 0.026 [decisive]
- suite diag: n 100 surv 0.000 ratio 0.750 tripod 0.053 [decisive]
- suite turn: n 200 surv 0.960 closed 0.009 progress 0.001 (l: surv 0.940 closed -0.010 progress -0.001; r: surv 0.980 closed 0.024 progress 0.003) [decisive]
- suite move_turn: n 200 surv 0.000 closed 0.027 progress 0.017 ratio 0.793 (l: surv 0.000 closed 0.017 progress 0.012 ratio 0.948; r: surv 0.000 closed 0.041 progress 0.023 ratio 0.740) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.026 (need >= 0.4; by hold: back 0.026, diag 0.053, fwd 0.041, lat_l 0.147, lat_r 0.114, move_turn 0.154, move_turn_r 0.034, settle 0.018, stand 0.226, turn_l90 0.214, turn_r90 0.317), completion 0.365 (need >= 0.7), yaw-progress rate turn_l90 -0.001, turn_r90 0.003 rad/s (net turn_l90 -0.001, turn_r90 0.003) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.182, diag 0.750, back 0.489, move_turn 0.948 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: lat_l) on slow__omni, training track_ratio_mean 0.251 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
- overlay PASS: overlay KRABBY_ACTION_BOUND=1.1 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_LOSS=0.001 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_RAMP=0.0001:0.001:500 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_RATE_W=-0.05 in params/env.yaml
- overlay PASS: overlay KRABBY_APEX_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_CLOCK_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_ENTROPY_COEF=0.0025 in params/agent.yaml
- overlay PASS: overlay KRABBY_FIELD_BLOCKS=14:28 in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_EDGES=wall in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_KINDS=0.4:0.4:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_PAD_R=1.7 in params/env.yaml
- overlay PASS: overlay KRABBY_FLAT_TERRAIN_DIFF=0.20:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_FLAT_TERRAIN_GEOM=site in params/env.yaml
- overlay PASS: overlay KRABBY_INIT_STD=0.8 in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_CLOCK_HIDE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_MIRROR_IMAGES=fa in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_OBS_LAYOUT=v2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25 in params/env.yaml
- overlay PASS: overlay KRABBY_PHASEOUT= in params/env.yaml
- overlay PASS: overlay KRABBY_PPO_HAND_DIAG=1 in params/agent.yaml
- overlay PASS: overlay KRABBY_RSI_FRAC=0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ACTION_DELAY=0:2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_BLOCKER_W=-0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CAM_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRASH_N=50 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRITIC_OBS=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_DYN_RATIO=0.7:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_FRICTION=0.25:1.25 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_RESTITUTION=0:0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_GROUND_COMBINE=multiply in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_LADDER=b4 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE_RULE=loc in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROP_NOISE=1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ROD_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK_GEOM=corridor in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_VOID_W=-1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_STD_PARAM=soft in params/agent.yaml
- overlay PASS: overlay KRABBY_TERRAIN_PROMOTE=0.7:0.4 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_LOSS consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_RAMP consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND consumed
- overlay PASS: log: [KNOB] KRABBY_STD_PARAM consumed
- overlay PASS: log: [KNOB] KRABBY_INIT_STD consumed
- overlay PASS: log: [KNOB] KRABBY_PPO_HAND_DIAG consumed
- overlay PASS: log: no PPO-construction field dropped by the runner
- overlay PASS: log: Mean action_bound printed (the bound loss ran)
- floor PASS: no floor at this stage

>>> ENTRY X03:p2a

### X04:p3a — ref:PF2_p3a s19 (reference) — 2026-10-29T18:09:17

- recipe `ad1c41b77191` on chain `PF2_p3a`, base `ad1c41b77191`, code_sha `794c4816a519`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:1.2', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '-0.05', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_PHASEOUT': '', 'KRABBY_FLAT_TERRAIN_GEOM': 'site', 'KRABBY_FIELD_PAD_R': '1.7', 'KRABBY_FIELD_BLOCKS': '14:28', 'KRABBY_FIELD_KINDS': '0.4:0.4:0.2', 'KRABBY_FIELD_EDGES': 'wall', 'KRABBY_FLAT_TERRAIN_DIFF': '0.20:1.0', 'KRABBY_TERRAIN_PROMOTE': '0.7:0.4', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_PROMOTE': '1', 'KRABBY_SITE_CRASH_N': '50', 'KRABBY_SITE_VOID_W': '-1.0', 'KRABBY_SITE_BLOCKER_W': '-0.5', 'KRABBY_SITE_SLACK': '1', 'KRABBY_SITE_GROUND_COMBINE': 'multiply', 'KRABBY_SITE_FOOT_FRICTION': '0.25:1.25', 'KRABBY_SITE_FOOT_DYN_RATIO': '0.7:1.0', 'KRABBY_SITE_FOOT_RESTITUTION': '0:0.5', 'KRABBY_SITE_ACTION_DELAY': '0:2', 'KRABBY_SITE_PROP_NOISE': '1.0', 'KRABBY_SITE_ROD_SCALE': '0.8:1.2', 'KRABBY_SITE_CAM_SCALE': '0.8:1.2', 'KRABBY_SITE_SLACK_GEOM': 'corridor', 'KRABBY_SITE_PROMOTE_RULE': 'loc', 'KRABBY_SITE_LADDER': 'b4', 'KRABBY_SITE_CRITIC_OBS': '1', 'KRABBY_PAYLOAD_KG': '0:90', 'KRABBY_PAYLOAD_ZERO_FRAC': '0.25', 'KRABBY_PAYLOAD_COM_XY': '0.10', 'KRABBY_PAYLOAD_COM_Z': '0.309', 'KRABBY_MAX_INIT_TERRAIN_LEVEL': '9'}`
- status **ok** | checkpoint `2026-10-29_18-05-28_seed19_X04_p3a_A15pB/model_196.pt` | resume `model_147.pt` | 50 its | wall 0.07 h
- smoke fail@2k 0.642 fail@end 0.642 coll@2k -0.005 ep_len@2k 273.097
- training translation floor: track_ratio_mean (last 500 its) 0.437 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.157 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.483 (move rows only 0.477) | heading_err_rms_mean 0.247 | block_steps_mean 35.489 | r_max_mean 0.662
- failure share flat 0.926 | obst 0.891 | campaign-wide 0.891
- slot fractions (logged): stand 0.044 | move 0.086 | turn 0.018 | move_turn 0.045 | rsi_frac_actual 0.000 | terrain_levels 2.964 | mean ep len 386.525 | prints 50
- check PASS: plant is A15+B (params/env.yaml usd path)
- check PASS: episode_length_s 40 in params
- check PASS: experiment crab_hex_omni_teacher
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
- check FAIL: ring generator installed (omni_ring_sparse/dense sub-terrain) in params/env.yaml
- check FAIL: omni RSI bank path (rsi_bank_omni.npz) in params/env.yaml
- WATCH gate_1c: n/a (no slow row on this stage)
- overlay PASS: overlay KRABBY_ACTION_BOUND=1.1 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_LOSS=0.001 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_BOUND_RAMP=0.0001:0.001:500 in params/agent.yaml
- overlay PASS: overlay KRABBY_ACTION_RATE_W=-0.05 in params/env.yaml
- overlay PASS: overlay KRABBY_APEX_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_CLOCK_W=0.001 in params/env.yaml
- overlay PASS: overlay KRABBY_ENTROPY_COEF=0.0025 in params/agent.yaml
- overlay PASS: overlay KRABBY_FIELD_BLOCKS=14:28 in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_EDGES=wall in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_KINDS=0.4:0.4:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_FIELD_PAD_R=1.7 in params/env.yaml
- overlay PASS: overlay KRABBY_FLAT_TERRAIN_DIFF=0.20:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_FLAT_TERRAIN_GEOM=site in params/env.yaml
- overlay PASS: overlay KRABBY_INIT_STD=0.8 in params/agent.yaml
- overlay PASS: overlay KRABBY_MAX_INIT_TERRAIN_LEVEL=9 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CLOCK_HIDE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_CMD_POOL=stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_DIR_BAND= in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_FACING=0.2:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_MIRROR_IMAGES=fa in params/agent.yaml
- overlay PASS: overlay KRABBY_OMNI_OBS_LAYOUT=v2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SLOTS=0.15:0.55:0.1:0.2 in params/env.yaml
- overlay PASS: overlay KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25 in params/env.yaml
- overlay PASS: overlay KRABBY_PAYLOAD_COM_XY=0.10 in params/env.yaml
- overlay PASS: overlay KRABBY_PAYLOAD_COM_Z=0.309 in params/env.yaml
- overlay PASS: overlay KRABBY_PAYLOAD_KG=0:90 in params/env.yaml
- overlay PASS: overlay KRABBY_PAYLOAD_ZERO_FRAC=0.25 in params/env.yaml
- overlay PASS: overlay KRABBY_PHASEOUT= in params/env.yaml
- overlay PASS: overlay KRABBY_PPO_HAND_DIAG=1 in params/agent.yaml
- overlay PASS: overlay KRABBY_RSI_FRAC=0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ACTION_DELAY=0:2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_BLOCKER_W=-0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CAM_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRASH_N=50 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_CRITIC_OBS=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_DYN_RATIO=0.7:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_FRICTION=0.25:1.25 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_RESTITUTION=0:0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_GROUND_COMBINE=multiply in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_LADDER=b4 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE_RULE=loc in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROP_NOISE=1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ROD_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK_GEOM=corridor in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_VOID_W=-1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_STD_PARAM=soft in params/agent.yaml
- overlay PASS: overlay KRABBY_TERRAIN_PROMOTE=0.7:0.4 in params/env.yaml
- overlay PASS: overlay KRABBY_YAW_W=0.2 in params/env.yaml
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_LOSS consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND_RAMP consumed
- overlay PASS: log: [KNOB] KRABBY_ACTION_BOUND consumed
- overlay PASS: log: [KNOB] KRABBY_STD_PARAM consumed
- overlay PASS: log: [KNOB] KRABBY_INIT_STD consumed
- overlay PASS: log: [KNOB] KRABBY_PPO_HAND_DIAG consumed
- overlay PASS: log: no PPO-construction field dropped by the runner
- overlay PASS: log: Mean action_bound printed (the bound loss ran)
- floor PASS: no floor at this stage

>>> ENTRY X04:p3a

