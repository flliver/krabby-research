"""PROBE K helper: add the code-audit tables (term keying, stand share, observability) to ../probe_stand.json.

Run after probe_stand.py. Pure bookkeeping: every value below was read from the cited file:line on 2026-10-29.
"""
import json
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "probe_stand.json"
D = json.loads(P.read_text())

ENV = "logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/params/env.yaml"
D["audit_terms"] = {
    "source": ENV + " (rewards: block, nonzero weights; scripts/stand_terms.py)",
    "rows": [
        # name, weight, env.yaml line, keyed on, pays stepping at c_eff=0?, penalises a quiet stand at c_eff=0?
        ["track_lin_vel_xy_exp", 1.25, 1548, "EFFECTIVE (slack twin)", "no", "no (pays it the max 1.25/s)"],
        ["penalty_tracking_error_l1", -2.0, 2578, "EFFECTIVE", "no", "no"],
        ["penalty_lin_vel_y (cross-command)", -3.0, 1560, "EFFECTIVE, gate |c_xy|>0.12", "no", "no"],
        ["reward_forward_progress_along_command", 0.6, 1588, "EFFECTIVE, gate 0.12", "no", "no"],
        ["reward_feet_air_time_positive", 0.8, 1894, "EFFECTIVE, gate |c_xy|>0.1 (rewards.py:877)",
         "no (raw-keyed it would: +0.025/s)", "no"],
        ["reward_stride_length", 0.5, 1923, "EFFECTIVE, gate 0.12 (crab_hex_stride_reward.py:89)", "no", "no"],
        ["penalty_foot_idle_when_forward", -0.12, 2046,
         "EFFECTIVE planar + col 2 of c_eff via _cmd_gate (rewards.py:61-91: max(|c_xy|, 1.2|c_wz|) > 0.12)",
         "no", "no (a stand has no idle foot)"],
        ["penalty_excess_feet_contact_forward", -0.2, 2083, "EFFECTIVE planar + col 2 of c_eff via _cmd_gate",
         "no", "YES when col 2 is nonzero: today's c_eff keeps the RAW wz (site_rewards.py:265-274) -> -0.4/s on a "
               "six-foot stand on every turn / move_turn hold"],
        ["reward_clock_schedule", 0.001, 1675, "RAW (SLACK_KEEP)", "yes, <= 0.001/s", "earns ~0 (product combine)"],
        ["reward_clock_swing_apex", 0.001, 1736, "RAW (SLACK_KEEP)", "yes, <= 0.001/s", "earns 0"],
        ["track_ang_vel_z_exp", 1.0, 1554, "RAW today (SLACK_KEEP); B1 yaw twin -> effective", "no", "only on turn "
         "holds without the yaw twin (1 - exp(-0.3^2/0.25) = 0.30/s)"],
        ["reward_yaw_progress", 1.0, 2775, "RAW today; B1 yaw twin", "no (pays rotation)", "no"],
        ["reward_tracking_yaw (reward_facing_exp)", 0.2, 2254,
         "RAW: reads command_manager.get_term(..).heading_target (crab_hex_omni_rewards.py:185-190), which the "
         "_SlackCommands view delegates unchanged (site_rewards.py:290-291)", "no", "no while heading is held"],
        ["penalty_tibia_deviation_in_stance", -0.28, 1983, "command-free", "no",
         "slightly: 6 loaded feet vs ~3-5 (-0.023 to -0.026/s vs march -0.012/-0.013/s)"],
        ["reward_action_rate", -0.05, 2389, "command-free", "no (costs march 0.061-0.068/s)", "no"],
        ["reward_delta_torques", -1e-6, 2416, "command-free", "no (costs march 0.090-0.104/s)", "no"],
        ["reward_lin_vel_z", -0.15, 1810, "command-free", "no", "no"],
        ["reward_orientation", -0.7, 1618, "command-free; 0 off parkour_flat (rewards.py:399-400)", "no", "no"],
        ["reward_collision (body / Hip / Femur, |F| > 0.1 N; tibia excluded)", -2.0, 2195, "command-free", "no",
         "no"],
        ["reward_feet_edge", -0.3, 2283, "command-free", "not modelled", "not modelled"],
        ["reward_feet_stumble", -1.0, 2334, "command-free", "not modelled", "not modelled"],
        ["penalty_site_void", -1.0, 2833, "command-free", "no", "no"],
        ["penalty_site_blocker_contact", -0.5, 2897, "command-free", "no", "no"],
    ],
    "zero_weight_stand_terms": {
        "reward_stance_support_feet_when_forward": "weight 0.0 (env.yaml:2114)",
        "reward_stand_stance_quality": "not in the cfg; added only by KRABBY_STAND_STANCE_W (rewards.py:1268-1299)",
        "isaaclab stand_still": "absent",
    },
    "terms_paying_quiet_stand": "none specifically: the stand's advantage over a march is the tracking terms at a "
                                "zero target (sway) plus action_rate / delta_torques",
}
D["stand_share"] = {
    "pilot_cmd_pool": "stand:0.15 of resamples (envs/pilot.train.env KRABBY_OMNI_CMD_POOL; env.yaml:3097); "
                      "slot_probs (0.15, 0.55, 0.1, 0.2) (env.yaml:3080-3084); resampling 10 s (env.yaml:2988-2990)",
    "pilot_tfevents_last100": {"stand_frac_actual": 0.1163, "pool_stand_draws": 0.1443, "turn_frac_actual": 0.0742,
                               "move_frac_actual": 0.4348, "move_turn_frac_actual": 0.17},
    "stand_slot_command": "planar exactly 0; wz from the facing relay unless KRABBY_OMNI_STAND_HOLD "
                          "(crab_hex_omni_command.py:376, 477-487, 796-800); STAND_HOLD unset in pilot / T* eval env",
    "history": {
        "S1 marches at stand": "2.83 steps/s at 0.135 m (PHASE2_REPORT.md:187-189)",
        "p2s ST2 (stand-slot support income, in-network)": "stopped the march but field_hard 0.8125 -> 0.6175 "
                                                          "(p2s_screen.md; PHASE2_REPORT.md:190-192)",
        "TG stand lead": "a hover artefact (PHASE2_REPORT.md:190-191; CHARTER §11)",
        "p2r": "in-network statue / BC never homed; a routed stand controller cost walking nothing "
               "(P2R_CLOSE.md lessons 1-2); F19 ships a separate stand network",
    },
}
D["observability"] = {
    "critic_group": "none: the env has only the 'policy' group (pilot env.yaml:1210-1211), agent obs_groups {} "
                    "(params/agent.yaml); the runner then uses the policy obs for the critic "
                    "(scripts/rsl_rl/modules/on_policy_runner_with_extractor.py:177-191). Same under v2 (no group "
                    "added by obs_layout.py).",
    "critic_input_now": "the full policy vector: v1 1149 / v2 1924 incl. priv_explicit, priv_latent (+ reserved 20 "
                        "in v2) and the 10-frame history",
    "runner_supports_critic_group": "yes (on_policy_runner_with_extractor.py:178-179, 188-196)",
    "checkpoint_load": "strict (actor_critic_with_encoder.py:261-262; runner load :950; eval "
                       "eval_crab_hex_gait.py:1310 runner.load): a critic of width W+k cannot load T*'s "
                       "critic.0.weight (512 x 1149) and an eval runner without the group cannot load a W+k "
                       "checkpoint",
    "mirror": "use_data_augmentation false (agent.yaml symmetry_cfg): critic obs never mirrored "
              "(ppo_with_extractor.py:1036-1043); the mirror refuses critic dim != policy dim only under "
              "augmentation (crab_hex_omni_mirror.py:566-567, 609-610)",
    "v2_reserved_20": "ACTOR channels: inside num_priv_latent 73 = 53 + 20 (obs_layout.py:184-185), read by the "
                      "actor's priv_encoder (actor_critic_with_encoder.py:34-41) and regularised toward the "
                      "proprio history encoder (ppo_with_extractor.py:1069); all 20 are assigned "
                      "(obs_layout.py:78)",
    "distillation": "exporter has no critic; the student imitates the actor -- critic-only channels never reach it",
}
P.write_text(json.dumps(D, indent=1, default=float))
print("ok")
