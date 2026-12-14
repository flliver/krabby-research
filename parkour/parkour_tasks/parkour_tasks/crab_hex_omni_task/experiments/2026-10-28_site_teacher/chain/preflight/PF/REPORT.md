# Candidate ladder `PF`

Plant **A15+B** (`assets/crab.usda (main)`), screen seed 19, confirm seed 16, 50 iterations per screen.

Driver: `parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/tools/run_candidates.py` (overlays on the `KRABBY_OMNI_PHASE` presets; the ledger is `ledger.json`, the user's answers go through `ledger_cli.py`).

`code_sha` `f996a87d2b6d6d27a3f3dab9b84a0b92c70df8cc419de9809fc7e8d984d38dd6` · `candidates.yaml` sha256 `b4c3a5eeaccb14c0f18decb27628c033332fe0a0b8fa3c6e5674cb3b4969d4b6`

| rank | id | kind | chain | change | conditional |
|---|---|---|---|---|---|
| 0 | PF_s1 | baseline | PF_s1 | the incumbent recipe at equal compute | — |

### X01:s1 — ref:PF_s1 s19 (reference) — 2026-10-29T06:17:45

- recipe `30c460a95efb` on chain `PF_s1`, base `30c460a95efb`, code_sha `f996a87d2b6d`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.2,fwd:0.2,side_l:0.2,side_r:0.2,back:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_SLOTS': '0.2:0.8:0:0', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '0', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_OMNI_OBS_LAYOUT': 'v2'}`
- status **ok** | checkpoint `2026-10-29_06-08-56_seed19_X01_s1_A15pB/model_49.pt` | resume `scratch (--from-scratch)` | 50 its | wall 0.03 h
- smoke fail@2k 0.034 fail@end 0.034 coll@2k 0.000 ep_len@2k 378.615
- training translation floor: track_ratio_mean (last 500 its) 0.165 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.000 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.208 (move rows only 0.208) | heading_err_rms_mean 0.044 | block_steps_mean 0.000 | r_max_mean 0.221
- failure share flat 0.133 | obst 0.094 | campaign-wide 0.085
- slot fractions (logged): stand 0.110 | move 0.299 | turn 0.000 | move_turn 0.000 | rsi_frac_actual 0.000 | terrain_levels 1.082 | mean ep len 657.707 | prints 50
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
- suite stand: n 100 surv 0.930 drift 0.064 [decisive]
- suite fwd: n 100 surv 0.000 ratio 0.642 tripod 0.088 [decisive]
- suite side: n 200 surv 0.655 ratio 0.009 tripod 0.319 (l: surv 0.570 ratio 0.048 tripod 0.303; r: surv 0.740 ratio -0.021 tripod 0.342) [decisive]
- suite back: n 100 surv 0.060 ratio 0.424 tripod 0.265 [decisive]
- suite diag: n 100 surv 0.010 ratio 0.394 tripod 0.155 [WATCH: untrained]
- suite turn: n 200 surv 0.580 closed 0.008 progress 0.001 (l: surv 0.630 closed 0.021 progress 0.003; r: surv 0.530 closed 0.000 progress -0.000) [WATCH: untrained]
- suite move_turn: n 200 surv 0.020 closed -0.006 progress -0.003 ratio 0.622 (l: surv 0.040 closed 0.013 progress 0.007 ratio 0.492; r: surv 0.000 closed -0.012 progress -0.009 ratio 0.824) [WATCH: untrained]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.088 (need >= 0.4; by hold: back 0.265, diag 0.155, fwd 0.088, lat_l 0.303, lat_r 0.342, move_turn 0.144, move_turn_r 0.135, settle 0.000, stand 0.075, turn_l90 0.322, turn_r90 0.325), completion 0.351 (need >= 0.7), yaw-progress rate turn_l90 0.003, turn_r90 -0.000 rad/s (net turn_l90 0.003, turn_r90 0.000) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.048, diag 0.394, back 0.424, move_turn 0.492 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: lat_l) on slow__omni, training track_ratio_mean 0.165 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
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

### X02:c6x — ref:PF_c6x s19 (reference) — 2026-10-29T06:24:30

- recipe `beb962672327` on chain `PF_c6x`, base `beb962672327`, code_sha `f996a87d2b6d`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:0.6', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '0', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_OMNI_OBS_LAYOUT': 'v2'}`
- status **ok** | checkpoint `2026-10-29_06-22-41_seed19_X02_c6x_A15pB/model_98.pt` | resume `model_49.pt` | 50 its | wall 0.03 h
- smoke fail@2k 0.505 fail@end 0.505 coll@2k 0.000 ep_len@2k 358.589
- training translation floor: track_ratio_mean (last 500 its) 0.367 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.000 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.388 (move rows only 0.392) | heading_err_rms_mean 0.137 | block_steps_mean 0.000 | r_max_mean 0.503
- failure share flat 0.796 | obst 0.809 | campaign-wide 0.703
- slot fractions (logged): stand 0.104 | move 0.186 | turn 0.035 | move_turn 0.044 | rsi_frac_actual 0.000 | terrain_levels 1.082 | mean ep len 554.250 | prints 50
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

### X03:p2a — ref:PF_p2a s19 (reference) — 2026-10-29T06:37:31

- recipe `3a017fe46650` on chain `PF_p2a`, base `3a017fe46650`, code_sha `f996a87d2b6d`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:1.2', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '-0.05', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_PHASEOUT': '', 'KRABBY_FLAT_TERRAIN_GEOM': 'site', 'KRABBY_FIELD_PAD_R': '1.7', 'KRABBY_FIELD_BLOCKS': '14:28', 'KRABBY_FIELD_KINDS': '0.4:0.4:0.2', 'KRABBY_FIELD_EDGES': 'wall', 'KRABBY_FLAT_TERRAIN_DIFF': '0.20:1.0', 'KRABBY_TERRAIN_PROMOTE': '0.7:0.4', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_PROMOTE': '1', 'KRABBY_SITE_CRASH_N': '50', 'KRABBY_SITE_VOID_W': '-1.0', 'KRABBY_SITE_BLOCKER_W': '-0.5', 'KRABBY_SITE_SLACK': '1', 'KRABBY_SITE_GROUND_COMBINE': 'multiply', 'KRABBY_SITE_FOOT_FRICTION': '0.25:1.25', 'KRABBY_SITE_FOOT_DYN_RATIO': '0.7:1.0', 'KRABBY_SITE_FOOT_RESTITUTION': '0:0.5', 'KRABBY_SITE_ACTION_DELAY': '0:2', 'KRABBY_SITE_PROP_NOISE': '1.0', 'KRABBY_SITE_ROD_SCALE': '0.8:1.2', 'KRABBY_SITE_CAM_SCALE': '0.8:1.2'}`
- status **ok** | checkpoint `2026-10-29_06-26-41_seed19_X03_p2a_A15pB/model_147.pt` | resume `model_98.pt` | 50 its | wall 0.07 h
- smoke fail@2k 0.556 fail@end 0.556 coll@2k -0.004 ep_len@2k 275.318
- training translation floor: track_ratio_mean (last 500 its) 0.356 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.121 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.404 (move rows only 0.405) | heading_err_rms_mean 0.238 | block_steps_mean 37.859 | r_max_mean 0.571
- failure share flat 0.892 | obst 0.859 | campaign-wide 0.873
- slot fractions (logged): stand 0.032 | move 0.084 | turn 0.032 | move_turn 0.029 | rsi_frac_actual 0.000 | terrain_levels 0.213 | mean ep len 351.846 | prints 50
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
- suite stand: n 100 surv 0.650 drift 0.085 [decisive]
- suite fwd: n 100 surv 0.000 ratio 0.562 tripod 0.000 [decisive]
- suite side: n 200 surv 0.210 ratio 0.312 tripod 0.155 (l: surv 0.000 ratio 0.375 tripod 0.173; r: surv 0.420 ratio 0.235 tripod 0.147) [decisive]
- suite back: n 100 surv 0.000 ratio 0.921 tripod 0.228 [decisive]
- suite diag: n 100 surv 0.000 ratio 0.639 tripod 0.000 [decisive]
- suite turn: n 200 surv 0.545 closed 0.025 progress 0.004 (l: surv 0.560 closed 0.008 progress 0.001; r: surv 0.530 closed 0.036 progress 0.006) [decisive]
- suite move_turn: n 200 surv 0.000 closed -0.001 progress -0.002 ratio 0.625 (l: surv 0.000 closed -0.025 progress -0.016 ratio 0.650; r: surv 0.000 closed 0.030 progress 0.019 ratio 0.604) [decisive]
- WATCH gate_1c: FAIL -- formation gate FAILED — walking-hold tripod 0.000 (need >= 0.4; by hold: back 0.228, diag 0.000, fwd 0.000, lat_l 0.173, lat_r 0.147, move_turn 0.028, move_turn_r 0.007, settle 0.015, stand 0.124, turn_l90 0.175, turn_r90 0.117), completion 0.214 (need >= 0.7), yaw-progress rate turn_l90 0.001, turn_r90 0.006 rad/s (net turn_l90 0.001, turn_r90 0.006) (need >= 0.05 rad/s on each), per-direction speed_ratio lat_l 0.375, diag 0.639, back 0.921, move_turn 0.650 (need >= 0.3 on each of lat_l, diag, back, move_turn; failing: none) on slow__omni, training track_ratio_mean 0.356 (need >= 0.6 over the last 500 its) (WATCH only: this gate never decides in the ladder)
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
- overlay PASS: overlay KRABBY_SITE_FOOT_DYN_RATIO=0.7:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_FRICTION=0.25:1.25 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_RESTITUTION=0:0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_GROUND_COMBINE=multiply in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROP_NOISE=1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ROD_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK=1 in params/env.yaml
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

### X04:p3a — ref:PF_p3a s19 (reference) — 2026-10-29T06:43:35

- recipe `5b8755197f6f` on chain `PF_p3a`, base `5b8755197f6f`, code_sha `f996a87d2b6d`
- overlay `{'KRABBY_OMNI_CMD_POOL': 'stand:0.15,fwd:0.14,side_l:0.09,side_r:0.09,back:0.09,omni:0.14,turn:0.1,fwd_turn:0.06,side_l_turn:0.035,side_r_turn:0.035,omni_turn:0.07', 'KRABBY_OMNI_SLOTS': '0.15:0.55:0.1:0.2', 'KRABBY_OMNI_DIR_BAND': '', 'KRABBY_OMNI_FACING': '0.2:1.2', 'KRABBY_YAW_W': '0.2', 'KRABBY_CLOCK_W': '0.001', 'KRABBY_APEX_W': '0.001', 'KRABBY_OMNI_CLOCK_HIDE': '1', 'KRABBY_OMNI_MIRROR_IMAGES': 'fa', 'KRABBY_RSI_FRAC': '0', 'KRABBY_OMNI_SPEED_ELLIPSE': '0.35:0.35:0.25', 'KRABBY_ACTION_BOUND_LOSS': '0.001', 'KRABBY_ACTION_BOUND_RAMP': '0.0001:0.001:500', 'KRABBY_ACTION_BOUND': '1.1', 'KRABBY_STD_PARAM': 'soft', 'KRABBY_INIT_STD': '0.8', 'KRABBY_ENTROPY_COEF': '0.0025', 'KRABBY_ACTION_RATE_W': '-0.05', 'KRABBY_PPO_HAND_DIAG': '1', 'KRABBY_PHASEOUT': '', 'KRABBY_FLAT_TERRAIN_GEOM': 'site', 'KRABBY_FIELD_PAD_R': '1.7', 'KRABBY_FIELD_BLOCKS': '14:28', 'KRABBY_FIELD_KINDS': '0.4:0.4:0.2', 'KRABBY_FIELD_EDGES': 'wall', 'KRABBY_FLAT_TERRAIN_DIFF': '0.20:1.0', 'KRABBY_TERRAIN_PROMOTE': '0.7:0.4', 'KRABBY_OMNI_OBS_LAYOUT': 'v2', 'KRABBY_SITE_PROMOTE': '1', 'KRABBY_SITE_CRASH_N': '50', 'KRABBY_SITE_VOID_W': '-1.0', 'KRABBY_SITE_BLOCKER_W': '-0.5', 'KRABBY_SITE_SLACK': '1', 'KRABBY_SITE_GROUND_COMBINE': 'multiply', 'KRABBY_SITE_FOOT_FRICTION': '0.25:1.25', 'KRABBY_SITE_FOOT_DYN_RATIO': '0.7:1.0', 'KRABBY_SITE_FOOT_RESTITUTION': '0:0.5', 'KRABBY_SITE_ACTION_DELAY': '0:2', 'KRABBY_SITE_PROP_NOISE': '1.0', 'KRABBY_SITE_ROD_SCALE': '0.8:1.2', 'KRABBY_SITE_CAM_SCALE': '0.8:1.2', 'KRABBY_PAYLOAD_KG': '0:90', 'KRABBY_PAYLOAD_ZERO_FRAC': '0.25', 'KRABBY_PAYLOAD_COM_XY': '0.10', 'KRABBY_PAYLOAD_COM_Z': '0.309'}`
- status **ok** | checkpoint `2026-10-29_06-39-45_seed19_X04_p3a_A15pB/model_196.pt` | resume `model_147.pt` | 50 its | wall 0.07 h
- smoke fail@2k 0.727 fail@end 0.727 coll@2k -0.005 ep_len@2k 246.128
- training translation floor: track_ratio_mean (last 500 its) 0.454 (gate floor 0.6)
- exposure (ring): reach_edge 0.000 | reach_obst 0.135 | field_frac 0.000 (steps 0.000) | goals_passed 0.000
- terrain-promotion telemetry: track_ratio_mean 0.511 (move rows only 0.503) | heading_err_rms_mean 0.238 | block_steps_mean 30.961 | r_max_mean 0.642
- failure share flat 0.963 | obst 0.933 | campaign-wide 0.961
- slot fractions (logged): stand 0.040 | move 0.078 | turn 0.025 | move_turn 0.029 | rsi_frac_actual 0.000 | terrain_levels 0.130 | mean ep len 332.681 | prints 50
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
- overlay PASS: overlay KRABBY_SITE_FOOT_DYN_RATIO=0.7:1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_FRICTION=0.25:1.25 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_FOOT_RESTITUTION=0:0.5 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_GROUND_COMBINE=multiply in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROMOTE=1 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_PROP_NOISE=1.0 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_ROD_SCALE=0.8:1.2 in params/env.yaml
- overlay PASS: overlay KRABBY_SITE_SLACK=1 in params/env.yaml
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

