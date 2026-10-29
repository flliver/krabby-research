# PROBE K: stand signal under the slack's zero target (review rec 8) and critic observability (rec 7)

CPU only, 2026-10-29. Nothing ran on the GPU or in Kit. No product code, campaign script, threshold, manifest, PLAN,
CHARTER or the review was edited. Written under `results/replan/` only:

- `scripts/probe_stand.py` (imports `probe_slack.py` unchanged for the GB predicate) writes `probe_stand.json`.
- `scripts/stand_audit.py` adds the code-audit tables to the same JSON.
- `scripts/stand_terms.py`, `stand_tags.py`, `stand_peek.py` and `stand_table.py` are readers.

Run: `CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour isaac_venv/bin/python <script>`.
Rows are the three blocker rows from probe S: pilot es1, T\* es1 and T\* es2.

## Bottom line

- **No active term pays marching in place when the effective target is 0.** `SLACK_SWAP` keys every planar gait
  and tracking term to `c_eff` (`site_task_knobs.py:92-114`): air time, stride, forward progress, cross velocity,
  excess feet and foot idle. The only stepping payers left on the raw command are the clock pair (`SLACK_KEEP`).
  They weigh 0.001 each, so together they are worth at most 0.002 per s.
- **Nothing pays a quiet stand as such.** No stand term is active (table §1). The stand wins only because it earns
  the full tracking reward at a zero target and pays no action-rate or torque-rate cost.
- **One real defect: the effective command's yaw column.** Today's `c_eff` keeps the raw yaw rate in column 2
  (`site_rewards.py:265-274`). The `*_when_forward` twins gate on max(|c_xy|, 1.2·|c_wz|) > 0.12
  (`rewards.py:61-110`, `omni_clock_turn_radius` 1.2 at `env.yaml:3253`). So on every turn and move_turn hold they
  stay on: `penalty_excess_feet_contact_forward` charges a six-foot stand 0.4 per s. If B1's yaw twin is built as
  PLAN_rev1 words it (the three yaw terms move to a yaw swap set; `PLAN_rev1.md:146-150`), on yaw-blocked turn and
  move_turn holds a **march beats the quiet stand by 0.09–0.12 per s**.
- **The second trap is the facing term.** `reward_facing_exp` reads `get_term(..).heading_target`
  (`crab_hex_omni_rewards.py:185-190`). The slack's command view passes `get_term` through unchanged
  (`site_rewards.py:290-291`). So a yaw twin built only on that view cannot zero the facing error.
- **Static payoff with one `c_eff` tensor** (the yaw twin zeroes column 2 for every twin; GB; per s; pilot es1 /
  T\* es1 / T\* es2):
  - **Moving holds:** quiet stand 2.42 / 2.42 / 2.42, march 2.15 / 2.12 / 2.12, push 0.79 / 0.79 / 0.77. Stand − march
    is **+0.27 / +0.30 / +0.30**; stand − push is +1.63 / +1.63 / +1.64.
  - **Turn holds (yaw-blocked):** stand − march +0.27 / +0.30 / +0.30.
  - **move_turn holds:** stand − march +0.17 / +0.21 / +0.19. On 22–27 % of these steps the target is still a turn
    in place.
  - **Answer:** with one tensor the quiet stand is the best of the three static responses everywhere.
- **The stand's margin over a march is small.** It is about one fifth of its margin over pushing. T\* already lives
  with a margin of the same size on its stand slot: 12 % of training time, every gate off at a zero command. It
  still marches there: six feet down on 1.1–1.3 % of eval stand-hold steps, 4.9 touchdowns per s. Expect the learned
  "stop" to be a march in place, not a statue. For gate e that is benign unless a marching knee touches the blocker
  (not checked).
- **Minimal fix (inside the one code move, no new knob).** Build one `c_eff` tensor:
  - Columns 0–1 are zeroed when planar-blocked, and column 2 is zeroed when yaw-blocked.
  - Every swapped term reads this tensor, planar twins and yaw twins alike.
  - Intercept `get_term(..).heading_target` for `reward_tracking_yaw`.
  - It all sits behind `KRABBY_SITE_SLACK_GEOM=corridor`; blank keeps today's path bitwise.
  - Add C1 truth-table rows: on a yaw-blocked turn hold, the excess-feet and foot-idle twins return 0 for a six-foot
    stand, and the facing twin returns 0.2.
  - Do not add a stand income to pilot-2. p2s ST2 is the precedent: it stopped the march, but field_hard fell
    0.8125 → 0.6175. An optional default-off knob is described in §3.
- **Observability.** The omni teacher has no separate critic group under v1 or v2. Its critic reads the whole
  policy vector (1149 / 1924), which already contains the privileged blocks and the 10-frame history.
  - **v2's 20 reserved channels belong to the actor.** They sit in the privileged latent, which is regularised
    toward the proprioceptive history encoder. Putting the predicate there would leak it into what the student must
    reproduce.
  - **A critic-only group is feasible** without changing the actor input. The checkpoint load is strict, though,
    so the critic's width has to stay the same across every load: the chain resumes, the evals, and pilot-2's warm
    start from T\*.
  - **Recommendation:** arm it in the v2 chain from s1, as an eval-carried knob. Leave it off in pilot-2.

## 1. Every active reward term in the site stage and the pilot: raw or effective command

**Sources.** The pilot's own dump: `logs/rsl_rl/crab_hex_omni_teacher/2026-10-29_03-14-29_SITE7_pilot/params/env.yaml`
(`scripts/stand_terms.py`; line = the term key). `envs/pilot.train.env` is "F19 p3b.distill.env (T\*'s
training-process env) + site + STOP-0 doses". The step-8 site stage (`chain/pipeline_site.yaml` p2a) reaches the same
term list through F19's p2a overlay plus the same `SITE_*` keys. That stage's dump does not exist yet (not checked
beyond the spec). The applier refuses any nonzero-weight term that is in neither `SLACK_SWAP` nor `SLACK_KEEP`
(`site_task_knobs.py:359-372`), so the classification below is exhaustive for nonzero weights.

| Term (weight, env.yaml line) | Keys on | Pays stepping at c_eff = 0? | Penalises a quiet stand at c_eff = 0? |
|---|---|---|---|
| track_lin_vel_xy_exp (1.25, :1548) | effective (twin) | no | no; it pays the stand its maximum, 1.25 per s |
| penalty_tracking_error_l1 (−2.0, :2578) | effective | no | no |
| penalty_lin_vel_y, cross-command (−3.0, :1560) | effective, gate \|c_xy\| > 0.12 | no | no |
| reward_forward_progress (0.6, :1588) | effective, gate 0.12 | no | no |
| reward_feet_air_time_positive (0.8, :1894) | effective, gate \|c_xy\| > 0.1 (`rewards.py:877`) | no (on the raw command it would pay +0.025 per s) | no |
| reward_stride_length (0.5, :1923) | effective, gate 0.12 (`crab_hex_stride_reward.py:89`) | no | no |
| penalty_foot_idle_when_forward (−0.12, :2046) | effective planar plus `c_eff[:, 2]` through `_cmd_gate` | no | no (a stand has no idle foot) |
| **penalty_excess_feet_contact_forward (−0.2, :2083)** | effective planar plus `c_eff[:, 2]` through `_cmd_gate` | no | **yes, −0.4 per s, whenever column 2 is nonzero.** Today it holds the raw wz |
| reward_clock_schedule / swing_apex (0.001 each, :1675 / :1736) | **raw** (`SLACK_KEEP`) | yes, ≤ 0.001 per s each | the stand earns about 0 |
| track_ang_vel_z_exp (1.0, :1554) | raw today; the B1 yaw twin makes it effective | no | only on turn holds without the twin (0.30 per s at 0.3 rad/s) |
| reward_yaw_progress (1.0, :2775) | raw today; B1 yaw twin | no (it pays rotation) | no |
| reward_tracking_yaw = `reward_facing_exp` (0.2, :2254) | raw, through `get_term().heading_target`, which the view does not intercept | no | no while the heading is held |
| penalty_tibia_deviation_in_stance (−0.28, :1983) | command-free | no | slightly: −0.023 to −0.026 per s (6 loaded feet) vs −0.012 / −0.013 for the march |
| reward_action_rate (−0.05, :2389), reward_delta_torques (−1e-6, :2416) | command-free | no; they cost the march 0.061–0.068 and 0.090–0.104 per s | no |
| reward_lin_vel_z (−0.15, :1810); reward_orientation (−0.7, :1618; 0 off `parkour_flat`, `rewards.py:399-400`) | command-free | no | no |
| reward_collision (−2.0, :2195; body, hips and femurs at \|F\| > 0.1 N; tibia excluded) | command-free | no | no |
| reward_feet_edge (−0.3, :2283), reward_feet_stumble (−1.0, :2334) | command-free | not modelled | not modelled |
| penalty_site_void (−1.0, :2833), penalty_site_blocker_contact (−0.5, :2897) | command-free | no | no |

**Stand terms with zero weight or not in the cfg:**

- `reward_stance_support_feet_when_forward`: weight 0 (`:2114`).
- `reward_stand_stance_quality`: added only by `KRABBY_STAND_STANCE_W` (`rewards.py:1268-1299`).
- No `stand_still` term exists.

**So nothing pays a quiet stand as such.**

**What the swap set already removes.** This is a counterfactual with no swap at all: the march and the stand under
the raw forward command at 0.25 m/s (`march/stand_raw_keyed_counterfactual_per_s`).

| Row | March | Stand | March − stand |
|---|---|---|---|
| pilot es1 | 0.78 | 0.54 | +0.24 |
| T\* es1 | 0.79 | 0.54 | +0.25 |
| T\* es2 | 0.79 | 0.54 | +0.26 |

The march wins on the raw command because excess feet charge the stand −0.40 per s and the air-time term pays the
march +0.025–0.027 per s. Review rec 8's "key stand gating to the effective target" is therefore already true for the
planar terms. The yaw column is not.

## 2. Zero commands in training, and the march history

**Share of zero commands.**

- **Stand slot.** `KRABBY_OMNI_CMD_POOL` gives stand 0.15 of resamples (`envs/pilot.train.env`; `env.yaml:3097`;
  slot_probs 0.15 / 0.55 / 0.1 / 0.2 at `:3080`; 10-s resampling). The pilot's tfevents, last 100 iterations:
  `stand_frac_actual` 0.116 (time), pool stand draws 0.144, turn slot 0.074 of time (planar 0, wz ≠ 0).
- **Stand-slot command.** The planar command is exactly 0. wz comes from the facing relay, because STAND_HOLD is
  unset (`crab_hex_omni_command.py:376, 477-487, 796-800`).
- **Comparison.** Published zero-command shares are 2–10 % (OA §3 [20, 21]). Here a zero target falls on 0.53–0.59 of
  blocker-tile moving steps (probe S), and the robot sees a nonzero command on every one of them.

**History of the march at zero command.**

- **S1 marches at stand:** 2.83 steps/s with 0.135 m lifts (`omni_phase2/PHASE2_REPORT.md:187-189`).
- **p2s ST2:** an in-network stand-slot support income stopped the march, but field_hard fell 0.8125 → 0.6175
  (`p2s_screen.md`; PHASE2_REPORT `:190-192`).
- **TG:** its "stand lead" was a hover artefact (`:190-191`, CHARTER §11).
- **p2r:** the in-network statue and the behaviour clones never homed the cams. A routed stand controller cost walking
  nothing (`P2R_CLOSE.md` lessons 1–2). F19 therefore ships a separate stand network.
- **T\* on these rows.** In its eval stand hold (seg 0, steady steps, zero command), T\* keeps stepping.

| | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| touchdowns / s (all six feet) | 5.93 | 4.97 | 4.91 |
| six-feet-down share | 0.005 | 0.011 | 0.013 |
| planar speed, mean / p90 (m/s) | 0.035 / 0.061 | 0.034 / 0.061 | 0.035 / 0.061 |

These are 665 / 665 / 637 s of stand-hold data. **The march is T\*'s learned response to a zero command.**

## 3. Static payoff with GB active (quiet stand vs march vs push, per s)

**Method.**

- **Steps.** Probe S's GB predicate, imported from `probe_slack.py` with the knee values from `probe_slack.json`, on
  every live step outside the fall window.
- **Contexts.** Moving holds (fwd / lat_l / diag / back) where planar-latched. move_turn where planar-latched. Turn
  holds where yaw-blocked.
- **Push.** The policy's own steps there.
- **March.** The same policy's eval stand-hold steps, re-scored with the context's targets.
- **Quiet stand.** Synthetic: v = 0, wz = 0, six feet down, constant action and torque. Tibia deviation is the
  march's loaded-foot mean × 6 (an upper bound; 0 at the default pose).
- **Weights** are the pilot env.yaml values.
- **Not modelled:** the clock pair (bounded at ≤ 0.002 per s), feet_edge, feet_stumble and orientation (0 off flat).
- **Two builds of `c_eff`:**
  - `one`: the yaw twin zeroes column 2 for every twin;
  - `today`: column 2 stays the raw wz for the planar twins, and the yaw twin moves only the three yaw terms.

**Stand − march and stand − push, per s (pilot es1 / T\* es1 / T\* es2):**

| Context (n steps, T\* es1) | `one`: stand − march | `one`: stand − push | `today`: stand − march |
|---|---|---|---|
| moving holds (81 947) | +0.271 / +0.296 / +0.295 | +1.626 / +1.627 / +1.641 | +0.216 / +0.243 / +0.242 |
| move_turn (14 609; yaw-blocked 0.73–0.78) | +0.172 / +0.207 / +0.192 | +1.166 / +1.070 / +1.068 | **−0.120 / −0.090 / −0.089** |
| turn holds, yaw-blocked (42 569) | +0.272 / +0.297 / +0.297 | +1.023 / +1.127 / +1.146 | **−0.116 / −0.087 / −0.087** |

**Totals in the moving context, `one`, per s:**

| | pilot es1 | T\* es1 | T\* es2 |
|---|---|---|---|
| quiet stand | 2.418 | 2.415 | 2.415 |
| march | 2.147 | 2.119 | 2.119 |
| push | 0.792 | 0.788 | 0.774 |

**Where T\* es1's +0.296 comes from:**

| Term | Stand − march |
|---|---|
| tracking exp (sway 0.034 m/s) | +0.047 |
| L1 | +0.068 |
| yaw-rate exp | +0.021 |
| action rate | +0.068 |
| torque rate | +0.104 |
| tibia | −0.013 |

**In `today`,** the stand pays −0.400 per s of excess feet on every turn and move_turn step, because the raw wz gate
is on for 100 % of them. In the moving holds the gate is on for 14 % of steps (the facing relay), giving −0.056 per
s.

**Is the quiet stand the best response?**

- **With one `c_eff` tensor: yes,** in every context. Stand − march is +0.17 to +0.30 per s; stand − push is +1.0 to
  +1.6 per s.
- **With today's column 2: no,** on turn and move_turn holds. Excess feet −0.2 × relu(6 − 4) makes a march the
  better static response there.

**Minimal fix and fit.** This is part of B1's own code, not a new knob.

- **One tensor.** `effective_command` returns one tensor, `torch.where(planar_blocked, 0, c_xy)` and
  `torch.where(yaw_blocked, 0, c_wz)`. Every name in `SLACK_SWAP` and the new yaw swap set reads it. Then
  `_cmd_gate`, `_clock_cmd_speed` and the yaw terms all see the same target.
- **Facing.** It needs a `get_term` interception on `_SlackCommands`: a heading_target view equal to the current
  heading on yaw-blocked rows. Alternatively, a dedicated facing twin.
- **Knob.** All of this sits behind `KRABBY_SITE_SLACK_GEOM=corridor`. With the knob blank, `c_eff` stays today's
  expression bitwise.
- **Clock pair.** It can stay raw: it is bounded at ≤ 0.002 per s, against a margin of 0.17–0.30. Its `SLACK_KEEP`
  rationale is to price the clock the action term runs (`site_task_knobs.py:115-117`).
- **C1 rows.** Add three truth-table rows on a yaw-blocked turn hold:
  - the excess-feet twin returns 0 for a six-foot stand;
  - the foot-idle twin returns 0;
  - the facing twin returns 0.2 at any heading error.

**Optional, not recommended for pilot-2.** A stand income keyed to the effective target. Rec 8 suggests a "contact
constant": for example, `stand_stance_income` (`crab_hex_clock_reward.py:168-206`) gated on "slack active ∧
c_eff = 0". It would fit the one move as a default-off knob, but:

- the only in-network precedent, p2s ST2, cost field_hard 0.20;
- gate e does not need a statue, because a march at zero net velocity does not push;
- arming it in pilot-2 would confound the B1 read.

**Rec 8's other branch: brake, then hand the hold to the stand network.** It is a deployment mode switch, and gate e
judges the teacher alone (PLAN_rev1 Literature table (d)). Not checked.

## 4. Observability (rec 7)

**Is there an asymmetric critic today? No.**

- The env has only the `policy` group (pilot `env.yaml:1210-1211`), and `obs_groups` is `{}` (`params/agent.yaml`).
- The runner sets `privileged_obs_type = None` and sizes the critic from the policy observation
  (`scripts/rsl_rl/modules/on_policy_runner_with_extractor.py:177-191`).
- So under v1 and v2 alike, the critic and the teacher actor read the same vector: 1149 or 1924 columns, including
  priv_explicit, priv_latent (plus v2's reserved 20) and the 10-frame history.
- The review's "critic already has history" (OA §9) holds.

**Can a corridor flag and the nearest-blocker distance go to the critic only? Yes,** through a `critic` observation
group (= the policy terms + k columns). The runner already supports it (`:178-179, 188-196`). Point by point:

- **Actor obs unchanged.** v1 1149 and v2 1924 are untouched. The width check reads the policy group only (`:175`).
  The v2 layout record describes the policy blocks only (`obs_layout.py:206-216`), so it is unaffected. Add a
  critic-width line to it, or the record will not describe the critic.
- **Checkpoint loading breaks if the critic width changes between saver and loader.**
  - The load is strict: `actor_critic_with_encoder.py:261-262`, called by the runner at `:950` and by evals at
    `eval_crab_hex_gait.py:1310` through `runner.load`.
  - **Pilot-2 (v1, warm start from T\* model_25992):** T\*'s critic.0.weight is 512 × 1149, so loading needs a
    zero-pad shim (and a check of the Adam state under `resume_alg_state: true`; not checked). Without the shim,
    leave the group off in pilot-2. That also keeps pilot-2 the exact replica plus three keys that R5 declares.
  - **v2 chain (from scratch):** arm the group in every stage from s1. Then every in-chain resume (s1 → … → c6x →
    site → p3a → p3b) has the same critic width; on the walker stages the extra columns are constants.
  - **Evals:** every eval runner must build the same group, or the strict load of a W + k checkpoint fails. So the
    knob must be an EVAL_CARRY key, like `KRABBY_OMNI_OBS_LAYOUT` (`obs_layout.py:97`), not an EVAL_STRIP key.
    Alternatively, the eval load can drop critic weights.
- **Mirror.** `use_data_augmentation` is false (agent.yaml `symmetry_cfg`), so the critic observation is never
  mirrored (`ppo_with_extractor.py:1036-1043`), and the mirror loss uses the policy obs only (`:1197-1216`). If
  augmentation is ever turned on, the mirror refuses a critic dim ≠ policy dim (`crab_hex_omni_mirror.py:566-567,
  609-610`). Keep the extras mirror-invariant scalars: flags and distance, not a bearing.
- **Distillation.** The exporter has no critic, and the student imitates the actor. Critic-only columns never reach
  the student.

**v2's 20 reserved channels are actor channels, and all of them are taken.**

- They are inside `num_priv_latent` 73 = 53 + 20 (`obs_layout.py:184-185`): mu_eff 6, payload 1, delay 1, soil
  sinkage 6, soil stiffness 6 (`:78`).
- The actor's priv_encoder reads them (`actor_critic_with_encoder.py:34-41`).
- priv_reg pulls that encoding toward the proprioceptive history encoder (`ppo_with_extractor.py:1069`).
- **Putting the predicate in the privileged latent would leak it.** Corridor occupancy depends on terrain ahead,
  which proprioception cannot reproduce. That widens the latent gap the student inherits (OA §9 [69]). So: critic
  group, never the latent.

**Why it matters.** The latch makes the reward depend on state the observation does not hold:

- Latched-only steps are 12–14 pp of moving-hold crash body-steps (`probe_slack_ablate.json`, raw 0.81–0.83 →
  latched 0.94–0.95).
- The history covers 0.2 s; the latch lasts the rest of the hold.
- Under v1, 13–14 % of blocked steps have no trigger inside the scan rectangle (probe S).

**Recommendation.**

1. Add a default-off knob in the one code move for a critic group: raw corridor flag, latched flag, yaw flag, and
   the nearest blocker-cell distance clipped at 2.5 m. Make it EVAL_CARRY, record its width, and give it a C1/C2
   check: with the knob blank, the dump has no `critic` group, bitwise.
2. Arm it in the v2 chain from s1.
3. Leave it off in pilot-2 (v1): no load shim is needed and the A/B stays clean.
4. Never use the reserved 20.

## 5. Not checked

- How a policy that has learned to stop actually stands. Every trajectory here comes from obedient policies.
- Whether a marching knee or tibia touches the blocker while stopped at it. The march payoff assumes no contact.
- Turning in place as a fourth behaviour on the 22–27 % of move_turn steps whose target stays a turn in place.
- Feet edge and stumble, and orientation on flat tiles.
- The clock pair's exact value. It is bounded at ≤ 0.002 per s.
- The site stage's own env dump: step 8 has not run, so its term list is taken from the spec and the applier's
  exhaustive KEEP / SWAP check.
- Payload 0–180 kg and site DR. The eval rows are at 0 kg.
- The critic-load shim, the Adam state under `resume_alg_state`, and the student loader path with a critic group.
- Whether the step-8 site stage resumes c6x with an unchanged critic width if the group were armed only from the
  site stage. It would not under strict load, which is why the recommendation is from s1.
- Training commands (10-s segments, up to 0.35 m/s). Only the eval schedule was replayed.
