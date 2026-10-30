# STOP-1b diag, angle "blockers": why pilot-2 did not learn to stop at blockers

CPU only (CUDA_VISIBLE_DEVICES=""), no Kit, no git writes. Nothing outside `results/stop1b/diag/` and the session
scratchpad was written; no product code, PLAN, CHARTER, thresholds or lines file was touched. Every number below comes
from a file listed in "Sources" (scripts under `diag/scripts/`, outputs beside this file). "Not measured" is said where
it applies.

Runs: T* = F19 p3b `model_25992`; pilot-1 = `SITE7_pilot` (old slack); pilot-2 = `SITE7b_pilot2` (GB corridor + latch +
yaw twin, B2/B3loc, B4; BLOCKER_W −0.5; no critic group). Eval rows: es1 `site_blockers__omni` of SITE7b_pilot2,
SITE9_tstar (same code_sha 525161a7) and SITE7_pilot, all `--banks` with the crash recorder.

## Bottom line

- **The incentive is there and it reaches the robot. The policy did not respond to it.** On pilot-2's own eval blocker
  row the product GB predicate covers 0.952 of crash body-steps and 0.977 of first crashes, with a lead p10 of 2.9 s.
  Training T4 is 0.996. At W −0.5 the realised static payoff is stop − push **+1.18 per s** at moving crash steps and
  **+1.33 per s** on latched steps before contact. Probe K over all computable terms: stand − push +1.64 per s, and a
  march in place (T*'s own zero-command gait) − push **+1.36 per s**. That matches PLAN_rev1 C3's +1.13 to +1.21.
- **No learning trend in 2000 iterations.** The training blocker tags are flat. Crash-given-blocked slope per 1000 its:
  chests −0.004 ± 0.026, walls −0.037 ± 0.030. Onsets, latched-only and yaw shares are flat too. Value loss, KL,
  clip fraction and explained variance are flat. Policy std drifts up, 0.802 → 0.813. All of this happened while the
  blocker columns climbed from level ≈ 1.2 to ≈ 5 (B2 worked).
- **Behaviour: no slowing at all.** Along-command speed / command on latched pre-contact steps is 0.956 for pilot-2,
  0.973 for T* and 0.957 for pilot-1. Paired pilot-2 − T* is −0.013 ± 0.010. There is no deceleration with time since
  latch onset or with distance. The stopped share is 0.4 %. In the 2 s before first contact pilot-2 is 0.0066 ± 0.0029
  m/s slower than T*, but pilot-1 shows the same shift (−0.0065 ± 0.0033), so this is generic pilot drift, not the slack.
- **The actor changed no more on latched states than anywhere else.** Measured by CPU forward on the observation banks:
  - RMS(μ_pilot2 − μ_T*) is 0.448 latched vs 0.445 free;
  - the conditioning ratio (how strongly the action follows the observed command, latched / free) is 0.995 vs T*'s
    0.985;
  - pilot-2 moved 0.039 of the way along T*'s own stop direction on latched states, against pilot-1's 0.036 with no slack.
- **Ranked cause: an optimisation bottleneck, not a missing or wrongly wired incentive.** Latched samples are 3.5 % of
  each batch. Every minibatch gradient is norm-clipped (grad_norm ≈ 12, max 1.0, clip share 1.0). The adaptive LR sits
  at ≈ 2e-5 with KL 0.0124 above its 0.01 target. Weight movement is diffusive: net / path is 0.18 for the backbone and
  0.17 for the scan encoder. The behaviour needed is an input-conditional exception: override a 0.25 m/s observed
  command from the scan. A network that barely uses its scan has to learn it from a few percent of a clipped, noise-
  dominated gradient.
- **What this predicts for the remedies:**
  - BLOCKER_W −1.0 adds nothing before contact (+1.33 per s stays +1.33);
  - a longer pilot extrapolates to ≈ 0;
  - a stand bonus adds to an incentive the policy already ignores;
  - the critic group alone fixes baseline noise, not the signal share;
  - a constraint with its own advantage stream (N-P3O cost critic) or blocker-scoped termination changes the signal's
    size and normalisation, so it is the only in-teacher remedy the evidence does not rule out;
  - a command-side shield uses a skill T* already has (marching in place at a zero command, 0.03 m/s), but it needs the
    gate-e overrule.

## 1. Training telemetry: any learning trend? (`b2_tf_trends.json`, `scripts/b2_tf_trends.py`)

Count tags are summed over windows; ratios come from window sums (count = logged × 24). The slope is OLS on 100-iteration
bin means, ± SE, per 1000 its. Columns are its 0–500 / 500–1000 / 1000–1500 / 1500–2000.

| pilot-2 tag (chests; walls) | windows | slope / 1000 its |
|---|---|---|
| blocked share | 0.366 / 0.355 / 0.366 / 0.420; 0.290 / 0.335 / 0.317 / 0.311 | +0.033 ± 0.013; +0.008 ± 0.029 |
| latched-only share | 0.033 / 0.037 / 0.051 / 0.053; 0.037 / 0.028 / 0.022 / 0.036 | +0.015 ± 0.006; −0.000 ± 0.007 |
| yaw-blocked share | 0.125 / 0.099 / 0.106 / 0.146; 0.086 / 0.107 / 0.088 / 0.089 | +0.014 ± 0.014; −0.004 ± 0.012 |
| **crash given blocked** (step share) | 0.251 / 0.250 / 0.237 / 0.267; 0.335 / 0.347 / 0.280 / 0.275 | −0.004 ± 0.026; −0.037 ± 0.030 |
| onsets per 1000 blocker-kind steps | 0.93 / 0.80 / 0.88 / 0.90; 0.72 / 0.76 / 0.76 / 0.69 | flat (≤ 1 SE) |
| T4 | 0.992–0.998; 0.995–1.000 | flat |
| crash episodes / ends (all levels) | 0.58 / 0.64 / 0.62 / 0.59; 0.54 / 0.59 / 0.58 / 0.55 | — |
| `site_level` | 2.16 / 4.89 / 5.22 / 5.07; 2.33 / 5.07 / 4.22 / 5.28 (first 50 its 1.22; 1.33) | +1.8 ± 0.4; +1.6 ± 0.4 |

The level-matched read (STOP-1b T3) is the only adjusted trend: −0.057 with SE_diff 0.043 (`stop1b_read.json`). That
is "not rising", and it is not a significant fall.

Rewards and PPO health. `Episode_Reward` is the all-env mean of the episode sum / 40 s. pilot-2 first 500 → last 500
its; pilot-1 in brackets:

- `penalty_site_blocker_contact`: −0.0043 → −0.0063 (−0.0041 → −0.0037). Slope −0.0008 ± 0.0007, flat.
- Planar slack twins: `track_lin_vel_xy_exp` 0.773 → 0.800 (0.752 → 0.754); `penalty_tracking_error_l1` −0.138 → −0.145;
  `reward_forward_progress` 0.072 → 0.073. Yaw twins: `track_ang_vel_z_exp` 0.722 → 0.747, `reward_yaw_progress` 0.0116 →
  0.0114, `reward_tracking_yaw` 0.139 → 0.143. None trends outside ≈ 1 SE. All are diluted over every column, so they
  cannot isolate the blocker envs.
- `reward_collision` −0.0077 → −0.0120 (slope −0.0030 ± 0.0015). It worsens as the blocker levels rise.
- `Loss/value_function` 0.0093 → 0.0102 (first / last 50 its: 0.0081 / 0.0096). Explained variance 0.965 throughout.
- `Loss/entropy` 20.81 → 21.01; `Policy/mean_noise_std` 0.802 → 0.813 (pilot-1 0.802 → 0.823). Std rises; it never
  collapses.
- `PPO/lr_applied` 1.88e-5 → 1.93e-5 (`Loss/learning_rate` 1.21e-5 → 1.23e-5); `PPO/kl_mean` 0.0124 throughout
  (desired_kl 0.01, `params/agent.yaml`). `PPO/clip_frac` 0.178.
- `PPO/grad_norm` 12.2 → 12.0 against `max_grad_norm` 1.0, so `PPO/grad_clip_share` is 1.0: every minibatch is clipped.
- Action-mean saturation: `PPO/sat1_rod` 0.52 → 0.50 and `sat1_cam` 0.45 → 0.49 (the share of |μ| > 1, with clip_actions
  1.0).

Batch share (tfevents counts): blocker-kind steps are 10.2 % of the 6144 samples per iteration, and blocked steps are
3.5 % (215 per iteration). Blocker episodes are 9.6 % of the estimated ends. The realised training blocker penalty is
about −2.25 per blocker episode (an estimate from the all-env mean, assuming every penalty falls in blocker envs). Spread
over all 8612 blocked seconds that is at most −0.19 per blocked second.

**Answer (1):** there is no learning trend in any blocker tag, reward term or PPO statistic over 2000 its, beyond
noise-level drifts. The only real trends are the curriculum climb (B2) and the std drift. Pilot-1 has the same flat
profile.

## 2. The incentive actually experienced (`b2_payoff_behaviour.json`, `scripts/b2_payoff_behaviour.py`)

The product predicate (probe S PRODUCT MODE: `corridor_flags`, `latch_sequence`, `blocker_distance_field`) was run on
each row's own rollout. Payoffs are static per second at W −0.5 (probe S: planar slack twins plus the blocker term;
probe K: every computable term, 'one' tensor).

| es1 blocker row | pilot-2 | T* (SITE9) | pilot-1 |
|---|---|---|---|
| GB TRUE on crash body-steps (moving / turn) | 0.952 (0.967 / 0.905) | 0.963 (0.968 / 0.949) | 0.961 (0.965 / 0.947) |
| GB TRUE at first crash | 0.977 | 0.965 | 0.954 |
| lead before first crash, p10 / p50 | 2.89 / 4.54 s | 2.76 / 3.96 s | 2.92 / 4.88 s |
| trigger in v1 rectangle (share of P steps) | 0.860 | 0.862 | 0.856 |
| moving crash steps: links per step | 1.165 | 1.139 | 1.196 |
| ... planar push as done / stop | 0.575 / 1.174 | 0.610 / 1.181 | 0.562 / 1.177 |
| ... **stop − push, W −0.5** (share of steps stop wins) | **+1.182** (0.971) | +1.140 (0.964) | +1.213 (0.973) |
| ... stop − push, W −1.0 | +1.765 | +1.710 | +1.811 |
| turn crash steps: yaw stop − push, W −0.5 / −1.0 | +0.660 / +1.205 | +0.684 / +1.244 | +0.666 / +1.210 |
| **latched moving steps before contact: stop − continue** | **+1.326** | +1.349 | +1.328 |
| probe K, latched moving holds: push / march / quiet stand total | 0.772 / 2.135 / 2.407 | 0.788 / 2.119 / 2.415 | 0.792 / 2.147 / 2.418 |
| ... march − push; stand − push; stand − march | +1.363; +1.635; +0.272 | +1.331; +1.627; +0.296 | +1.355; +1.626; +0.271 |
| probe K turn holds (yaw-blocked): stand − push | +1.109 | +1.127 | +1.023 |

The push total's main terms (pilot-2, latched moving):

- `track_lin_vel_xy_exp` 0.587 against the march's 1.211;
- `penalty_tracking_error_l1` −0.364 against −0.063;
- `penalty_site_blocker_contact` −0.232;
- `reward_collision` −0.152.

**Answer (2):** yes. The corridor slack zeroes the target on 0.95–0.97 of the steps where pilot-2 pushes into a blocker.
It is already on 2.9 s or more before the first contact in 90 % of episodes. The realised return of stopping vs pushing
under pilot-2's real dose is +1.18 per s at contact. That is PLAN_rev1's C3 +1.13 to +1.21, reproduced on the trained
policy's own rollout.

Most of that margin is tracking income, which the robot earns as soon as it stops on a latched step. Before contact the
blocker term contributes nothing: stop − continue is +1.33 per s there, and the blocker term is 0 until the first
contact.

## 3. Behaviour before and during contact (same script)

The ratio is the along-command speed v_b · ĉ / |c|. "lat" = moving hold, GB latched, before the first crash, no crash at
the step.

| es1 | pilot-2 | T* | pilot-1 |
|---|---|---|---|
| lat ratio, mean (p10 / p50 / p90) | 0.956 (0.67 / 0.98 / 1.22) | 0.973 (0.67 / 0.99 / 1.26) | 0.957 (0.62 / 0.99 / 1.25) |
| unlatched moving ratio, mean (gait baseline) | 0.930 | 0.925 | 0.911 |
| lat speed, mean | 0.228 m/s | 0.233 | 0.229 |
| lat stopped share (\|v\| < 0.05) / unlatched | 0.0040 / 0.0072 | 0.0063 / 0.0104 | 0.0072 / 0.0075 |
| lat ratio by time since onset, 0–0.5 / 0.5–1 / 1–2 / 2–4 / 4+ s | 0.94 / 0.93 / 0.94 / 0.94 / 0.99 | 0.95 / 0.94 / 0.97 / 0.95 / 1.01 | 0.94 / 0.93 / 0.95 / 0.94 / 0.98 |
| lat ratio by root distance, 0–0.8 / 0.8–1.2 / 1.2–1.6 / 1.6–2.0 m | 0.97 / 0.99 / 0.93 / 0.95 | 0.99 / 0.98 / 0.96 / 0.97 | 0.99 / 0.97 / 0.94 / 0.96 |
| 2 s before the first crash: ratio / speed / command | 0.938 / 0.227 / 0.236 | 0.958 / 0.234 / 0.237 | 0.937 / 0.228 / 0.234 |
| ... latched share in those 2 s | 0.986 | 0.978 | 0.972 |
| in contact (moving): ratio mean | 0.23 | 0.235 | 0.224 |
| turn holds, yaw-blocked wz / cmd (free) | 0.49 (0.53) | 0.56 (0.58) | 0.48 (0.52) |

Paired by env index (same terrain, env seed 1):

| difference | n | mean ± SE |
|---|---|---|
| pilot-2 − T*, ratio in the 2 s before the first crash | 81 | −0.020 ± 0.017 |
| pilot-2 − T*, speed in those 2 s | 81 | −0.0066 ± 0.0029 m/s |
| pilot-2 − T*, lat ratio | 93 | −0.013 ± 0.010 |
| pilot-2 − T*, first-crash time | 85 | +0.76 ± 0.50 s |
| pilot-1 − T*, speed in those 2 s | 80 | −0.0065 ± 0.0033 m/s |
| pilot-1 − T*, first-crash time | 86 | +0.95 ± 0.41 s |
| pilot-2 − pilot-1, speed in those 2 s | 82 | −0.0005 ± 0.0035 m/s |
| pilot-2 − pilot-1, lat ratio | 92 | +0.0003 ± 0.0079 |

**Answer (3):** pilot-2 did not slow. Latched or not, near or far, early or late in the latch, it walks at about 0.95 of
the command until the knee hits, then slides at ≈ 0.23 of it. The 2.8 % pre-contact slowdown vs T* also appears in
pilot-1, which had no corridor slack. Pilot-2 − pilot-1 is 0.000.

The yaw twin likewise left turn-in-place unchanged: blocked wz / cmd is 0.49 against 0.53 free. T*'s gap is the same
(0.56 vs 0.58), so it is a geometry effect.

## 4. Causes, ranked

Policy-change evidence comes from `b2_policy_probe.json` (CPU forward of T*, pilot-1 and pilot-2 on the banks; the own
forward equals the recorded action after the harness's clip ±1, max diff 1.4e-6) and from `b2_weight_change.json`.

| rank | cause | verdict | evidence |
|---|---|---|---|
| 1 | **PPO update budget / noise vs signal share** (the optimiser cannot carve a 3.5 % conditional exception in 2000 its at this step size) | **supported** | latched samples are 3.5 % of the batch; grad_clip_share 1.0 at grad_norm ≈ 12 vs max 1.0; lr_applied ≈ 1.9e-5 with KL 0.0124 > 0.01, so the LR is pinned; net / path parameter movement 0.18 (backbone, 0.0998 / 0.549) and 0.17 (scan encoder, 0.058 / 0.344), close to the ≈ 0.22 of a pure random walk over 20 steps; on latched states RMS Δμ(pilot-2 − T*) is 0.448 vs 0.445 free, the conditioning ratio is 0.995 (T* 0.985, pilot-1 1.08), and the projection on T*'s stop direction is 0.039 vs pilot-1's 0.036 (no slack); on T*'s banks 0.074 vs 0.062 |
| 2 | **Conditioning on an under-used input** (stopping means overriding an observed 0.25 m/s command from the scan) | supported as the mechanism that makes (1) bind | the actor sees the raw command and has to read the latch from the scan. The trigger is inside v1 on 0.86 of P steps, so the information is there, but the network barely uses the scan: STOP-1 saliency 1.01 and scan weights moved 3 % in pilot-1 (`stop1/diag/SYNTHESIS.md` §2.3). Pilot-2's scan encoder moved 5.8 % vs pilot-1's 6.3 %, and nothing was specific to the latch |
| 3 | insufficient incentive | **rejected** as the main cause | stop − push +1.18 per s (W −0.5) and march − push +1.36 per s on latched moving holds. The mean reward per policy step is ≈ 53 / 1590 = 0.033 (`Train/mean_reward`, `mean_episode_length`); the stop margin per step is 1.33 × 0.02 = 0.027, so it is of the order of the whole per-step reward. The target behaviour is already in T*'s repertoire: march at zero command, planar speed 0.032 m/s, 5.3 touchdowns per s (probe K) |
| 4 | critic cannot see the latch | minor (adds baseline noise, does not remove the signal) | the slack pays immediately in r_t, so GAE credits a stop without the critic. The critic sees the same scan and command as the actor; latched-only steps are 4–5 % of blocker steps; explained variance 0.965. The baseline error on latched states was not measured |
| 5 | exploration (std too small) | rejected in the stated form | std 0.80 → 0.81, never small. But about half of the action dims have \|μ\| > 1 under clip ±1 (sat1 0.45–0.52), so part of the noise is clipped away, and per-step Gaussian noise does not explore a coherent multi-step stop. That folds into (1)–(2). Not quantified |
| 6 | credit assignment (penalty after commitment) | rejected for the slack, true for the blocker term | the slack's +1.33 per s is paid on every latched step from onset (lead p10 2.9 s). Only the −0.5 term arrives after commitment: 2.9 s or more later, against γ = 0.99, horizon ≈ 2 s at dt 0.02 |
| 7 | too few iterations | partly: true but not sufficient | no trend in 2000 its (§1). A linear extrapolation of the level-matched T3 (−0.057 per 750 its at SE 0.043) to 4000 its is ≈ −0.15 at best on training crash share, with eval behaviour unchanged at 2000 |
| 8 | penalty mostly paid on unavoidable contacts | rejected | GB covers 0.95 of crash body-steps with lead ≥ 2.9 s at p10; probe G's stop from 0.21–0.24 m/s takes p90 0.48 s (PLAN_rev1 rec 10) |
| 9 | wiring defect | not found (medium) | `params/env.yaml` swaps 11 nonzero-weight terms to their slack twins (planar, gait-gate, yaw and facing; `*_slack` / `*Slack`); training T4 0.996 against C3's 0.996; acceptance C3 max diff 0.0. **Not measured:** the per-step twin reward values inside the Kit env (no per-step reward recording) |

Context, not a cause: B2 moved the training blocker columns from level ≈ 1 to ≈ 5. Pilot-2 therefore trained on harder
blocker tiles than pilot-1, with crash-episode share 0.55–0.64 against `site_crash_frac` 0.48–0.59, which makes "no fall
in crash given blocked" mildly better than flat at matched level (T3 −0.057).

## 5. Remedies: what the evidence predicts

| remedy | prediction | why (evidence) |
|---|---|---|
| **pilot-3, BLOCKER_W −1.0, same code** | R2 stays below half (high-medium) | it lifts stop − push at crash steps from +1.18 to +1.77 per s, but leaves the pre-contact latched margin at +1.33, which is where stopping has to start. Probe K's latched-hold stand − push goes from 1.64 to ≈ 1.87 (the push carries −0.23 of blocker term). A +1.2–1.6 per s margin on 3.5 % of samples produced no latch-specific change (§4 row 1), so +15–45 % on the same share is unlikely to cross it. OA §2 predicts the compromise persists. It costs +1.64–1.88 GPU-h for a likely null |
| **constraint: blocker-scoped CaT termination or N-P3O cost critic** (second code move) | the only in-teacher option the evidence does not rule out (low-medium; no Krabby data) | it changes the signal, not just its size. N-P3O gives contact its own critic and an advantage normalised on its own, so the 3.5 % share is no longer swamped in the shared advantage. CaT turns a contact into a loss of the remaining episode value instead of −0.58 per s. Both still have to be learned through the same clipped, LR-pinned optimiser. Termination also changes B2–B4's denominators (PLAN_rev1 row c). It costs ≈ +2.7–3.2 GPU-h with a cap decision (Q5 c) |
| **longer pilot (4000 its)** | R2 stays below half (medium-high) | flat tags (§1), diffusive weights, no latch-specific policy change. Doubling a ≈ 0 trend stays ≈ 0. Iterations matter only if paired with a change in step size or signal share |
| **critic group (v2 chain only)** | small alone (medium) | it removes the latch ambiguity from V, but the slack already pays in r_t, explained variance is 0.965, and the critic sees the scan. It is still worth keeping for the v2 chain (rec 7) and for an N-P3O cost critic, which would need it. It cannot be tested in a v1 pilot |
| **explicit stand bonus** | no stopping gain, real regression risk (medium) | the stand / march − push gap is already +1.36 to +1.64 per s and ignored. A bonus repeats p2s (walls 0.81 → 0.62; PLAN_rev1 rec 8), and over-refusal now reads clean (R4 met), which a bonus would put at risk |
| **drop blockers from the teacher (shield / separate layer; gate e overrule)** | most likely to meet the stop behaviour (medium-high), but only by a user overrule of U3 / settled 8 | the teacher's own stop skill exists: march at zero command 0.032 m/s; stop from 0.21–0.24 m/s in p90 0.48 s (probe G). The GB predicate is already a command-side test with lead p10 2.9 s, and the trigger is in v1 on 0.86 of P steps. A filter that zeroes the command where GB is TRUE uses T*'s strongest mapping (command → velocity) instead of fighting it. The literature's dominant design: REASAN's shield 90.5 / 81.9 % (OA §7). Gate e judges the teacher alone, so this is an overrule |
| not in the brief: **optimiser / sampling changes** (LR floor, max_grad_norm, desired_kl; more blocker columns) | not measured; follows directly from cause 1 | blocked samples are 3.5 % at a pinned LR with every minibatch clipped. Raising the blocker share (2 of 20 columns today) or the step size attacks the binding constraint. Both are dose or optimiser changes with gate-a risk; not evaluated here |

## Not measured

- Per-step twin reward values inside the Kit training env (the wiring check is config plus T4 plus acceptance only).
- The critic's value error on latched states, the per-step reward and advantage variance, and the gradient share of
  latched samples after clipping.
- Any rollout of a policy that actually stops; any constraint formulation; any shield.
- T* es2, pilot-2 es2 (es1 only here).

## Sources

`results/stop1b/diag/`:

| file | from | what |
|---|---|---|
| `b2_tf_trends.json` | `scripts/b2_tf_trends.py` on `scripts/b2_tf_dump.py` npz dumps (scratchpad `b2/pilot{1,2}.npz`) of the two runs' tfevents | §1 |
| `b2_payoff_behaviour.json` | `scripts/b2_payoff_behaviour.py`: probe S / K PRODUCT MODE plus behaviour, three es1 rows | §2–3 |
| `b2_policy_probe.json` | `scripts/b2_policy_probe.py`: `teacher_load.py` forward on `site_rec/bank_w00.npz` | §4 |
| `b2_weight_change.json` | `scripts/b2_weight_change.py` | §4 |

Also read: `results/stop1b/stop1b_read.json` (T3, T4, R2, V); `results/stop1/diag/{SYNTHESIS,blockers}.md`;
PLAN_rev1 (B1, C3, recs, Q5); CHARTER entries from R2 to STOP 1b; `lit-review-obstacle-avoidance.md` §2, §6, §7, §9;
pilot-2 `params/env.yaml` and `agent.yaml`.

Run: `CUDA_VISIBLE_DEVICES= PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour /home/nickmagus/krabby/isaac_venv/bin/python -B <script> <out>`.
