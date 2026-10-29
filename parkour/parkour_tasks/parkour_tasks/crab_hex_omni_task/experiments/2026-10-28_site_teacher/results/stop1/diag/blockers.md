# STOP-1 diag, question B: blocker crashes (~90 % of episodes, T* and pilot alike)

CPU only. Nothing outside `results/stop1/diag/` was written, and no product code, campaign script, threshold or
CHARTER was edited. Every number below comes from one of the JSON files in this directory, which the scripts in
`scripts/` produced (listed at the end). Rows read:

| label | stamp |
|---|---|
| pilot es1 | `outputs/site_teacher/rows/lr/SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29` (model_27991) |
| T* es1 | `.../SITE6_tstar/site_blockers__omni/seed001/2026-10-29_05-14-56` |
| T* es2 | `.../SITE6_tstar/site_blockers__omni/seed002/2026-10-29_05-20-42` |

Episodes that end at step 0 or 1 are excluded. In es1 that is env 13, 22, 27, 28 and 78 in both arms, the same set
`stop1_read.json` uses. In es2 it is the row's own 9 envs (3, 4, 17, 27, 39, 68, 79, 88, 96). My crash test reproduces
the official `attribution.crash_attribution` per episode: an assert passed on every episode. It also reproduces the
STOP-1 rates: pilot 0.916 and T* es1 0.905 (`stop1_read.json` lines 286 and 301). T* es2 is 0.901 over 91 live
episodes.

## 1. What the statistic counts (code read)

- **Recorder** (`scripts/site_rec.py:180-187`). Before every `env.step`, it records
  `f_xy = ‖contact_forces.net_forces_w_history[:, 0, nf_ids, :2]‖`, stored as float16. This is the horizontal norm of
  the total net contact force on 19 non-foot links: `body`, the six `*_Hip`, the six `*_Femur` and the six `*_Tibia`,
  resolved by name. It also records each link origin's xy (`body_pos_w`) and the heading. The force is the link's
  total contact force, so it is not filtered to blocker contact: ground, blocker and self contacts are summed.
- **Crash step** (`attribution.crash_steps`, which calls `site_task_math.blocker_contact`). A step is a crash step
  when some link has `f_xy > crash_n` (50 N) and that link is "near" a blocker. "Near" means the link ORIGIN lies on a
  blocker raster dilated by 2 px (0.16 m, Chebyshev, so up to 0.226 m on the diagonal). For the chassis, any of its 9
  footprint points counts. The near test is about the link origin, not the contact point.
- **Crash episode** (`crash_attribution`). An episode is a crash episode if it has any crash step before its fall
  window (the last 1.0 s before a non-timeout end). `readout.blocker_crash_live` then drops the step-0 deaths. The
  training term `site_rewards.penalty_site_blocker_contact` (weight −0.5) uses the identical arithmetic: the number of
  links in blocker contact per physics step. The promotion `crash` flag is the same test (`omni_parkour_event.py:438`).
- **Older term.** F19's `reward_collision` (weight −2.0, `env.yaml:2195-2224`) counts `body` / `.*_Hip` / `.*_Femur`
  with `‖F‖ > 0.1 N`, against any surface. It does not cover the tibia. Until the site term arrived, the tibia was the
  one non-foot link nothing penalised.

## 2. Is it real contact or a measurement artifact? Real.

| check | pilot es1 | T* es1 | T* es2 |
|---|---|---|---|
| crash-episode rate (live) | 0.916 | 0.905 | 0.901 |
| episodes with a crash in the prologue or stand hold | **0.000** | **0.000** | **0.000** |
| min live spawn distance, any non-foot link to a blocker cell | 0.80 m | 0.80 m | 0.51 m |
| spawn root to blocker, p10 | 2.07 m | 2.07 m | 2.01 m |
| first-crash time, p10 / p50 | 16.3 / 24.1 s | 16.4 / 21.9 s | 17.4 / 22.0 s |
| crash steps per crash episode, p50 (p10 to p90) | 457 (195 to 1060) | 544 (148 to 1119) | 522 (166 to 1051) |
| separate contact runs per crash episode, p50 | 28 | 29 | 30 |
| longest run, p50 | 98 steps (2.0 s) | 106 (2.1 s) | 95 (1.9 s) |
| crash-episode rate at F > 50 / 100 / 300 / 500 / 1000 N | .916/.916/.916/.905/.884 | .905/.905/.895/.895/.884 | .901/.890/.868/.857/.846 |
| crash-episode rate with at least 250 crash steps | 0.747 | 0.768 | 0.703 |
| crash body-step force, p25 / p50 / p90 | 275 / 512 / 1170 N | 297 / 572 / 1270 N | 303 / 591 / 1374 N |
| \|F_xy\| > 50 N rate, link NOT near a blocker (ground control) | 0.46 % of body-steps | 0.29 % | 0.31 % |
| \|F_xy\| > 50 N rate, link near a blocker | 32.6 % | 32.9 % | 33.4 % |

Sources: `blk_crash_diag.json` and `blk_geom_diag.json`. For comparison, on field_light (no blockers) the non-foot
`|F_xy|` p99 is 0 N and p99.9 is 90 to 94 N (`stop0_read.json`, `crash_force_quantiles`).

Each incidental explanation the brief listed is ruled out:

- **Spawn or first steps:** zero episodes crash in the prologue or the stand hold. No link starts within 0.5 m of a
  blocker. The step-0 deaths are env-index specific: the same 5 indices die in both es1 arms and a different 9 die in
  es2, and those robots start 0.7 to 2.0 m from any blocker. So they are not blocker deaths.
- **Threshold vs normal leg-wall contact:** the rate is flat from 50 N to 300 N and is still 0.85 to 0.88 at 1000 N.
  The forces are large: the median crash body-step is about 500 to 600 N horizontal, for a 159 kg chassis plus up to
  180 kg payload.
- **Brushing while stepping or standing beside a blocker:** contact is sustained, about 15 % of the episode
  (`crash_step_frac` p50 0.13 to 0.15). Only 1 to 2.5 % of first crashes come from a robot that was stopped in the
  0.5 s before (speed_pre < 0.05). The speed in the 0.5 s before the first crash is 0.21 to 0.23 m/s against a command
  of 0.22 to 0.25, and contact cuts it to 0.14 to 0.18 m/s. At the first crash, the root distance to the blocker was
  falling in 75 to 84 % of cases.
- **The kind raster catching ground:** high force near a blocker is 70 to 110 times more frequent than away from one.
  The contacting links sit beside the blocker face, below its top. Tibia origin z is 0.52 to 0.69 m above the floor
  (p10 to p90), which is 0.4 to 1.35 m below the local blocker top. Only 4.5 % of tibia crash steps have the origin on
  a blocker cell; the rest are in the dilation band beside the face.
- **Undercount, not overcount:** of the high-force non-foot contacts that the 0.16 m origin test calls "far", 27 to
  44 % are within 0.5 m of a blocker cell. These are probably shank contacts whose link origin lies outside the band
  (`blk_geom_diag.json`, `far_highforce_dist_to_blocker`). Episode-level crash is saturated anyway.

**Which bodies.** These are the shares of crash body-steps. The episode rate counts an episode once per group if that
group ever crashed in it.

| body group | share of crash body-steps (pilot / T* es1 / T* es2) | episode rate (pilot / T* es1 / T* es2) |
|---|---|---|
| tibia | 0.855 / 0.836 / 0.822 | 0.884 / 0.863 / 0.857 |
| femur | 0.082 / 0.086 / 0.106 | 0.579 / 0.558 / 0.440 |
| chassis (`body`) | 0.063 / 0.078 / 0.072 | 0.211 / 0.263 / 0.198 |
| hip | ≈ 0 | 0.02 / 0.02 / 0 |
| any link except the tibia | n/a | **0.632 / 0.621 / 0.538** |

- The first crash is a tibia contact in 68/87, 70/86 and 66/82 episodes.
- Tibia contacts happen at the knee line. In the body frame the tibia origin is at |y| p50 1.10 m and |x| p50 0.33 m.
  The first crash is lateral (|y| > |x|) in 88 to 93 % of episodes.
- Right-side tibias carry 74 to 76 % of crash body-steps in all three rows (RR alone is 35 to 40 %). Why the right side
  dominates was not checked.
- The chassis root is above the local blocker top in 23 to 36 % of chassis crash steps. Root z is about 1.13 m above
  the floor, and chest tops at d 0.6 to 1 are 0.96 to 1.2 m, so the chassis is riding or scraping chest tops.

**When.** The first crash falls in the lat_l hold in 38 to 46 episodes per row, then diag (11 to 26), fwd (10 to 21),
turn_l90 (5 to 7) and back (4 to 7). Crash body-steps by hold: diag 0.36, back 0.20 to 0.21, turn_l90 0.18 to 0.21,
lat_l 0.12 to 0.16, move_turn 0.02 to 0.07, turn_r90 0.04 to 0.05, fwd 0.01 to 0.02.

- 22 to 24 % of crash body-steps happen with a zero planar command, during the turn holds: the legs sweep into a
  blocker while the robot turns in place.
- At the first crash the robot is 1.6 to 4.3 m from spawn (p50 2.2) and its root is 0.5 to 1.44 m from the nearest
  blocker cell (p50 1.15 to 1.22).

**Is gate e measuring the right thing?** Yes, within its own definition. It counts real, sustained, high-force contact
of non-foot links against blocker faces, made while the robot walks or turns into the blocker as commanded. The only
open definition question is whether a knee or tibia pressed against a wall counts as a "crash". PLAN line 318 says any
non-foot contact counts. Even if it did not, the gate would still fail: excluding the tibia gives 0.54 to 0.63, and
counting the chassis alone gives 0.20 to 0.26. Both are far above the 0.10 line. No re-definition can rescue gate e;
the behaviour has to change.

## 3. Why the robot crashes: the schedule drives it in, and nothing in training teaches it to refuse

**Eval commands** (`manifests/scenarios_site.yaml:543-600`). The blocker row runs field_hard's schedule: stand 8 s,
fwd 0.25 m/s, lat_l 0.22, diag 0.25, back 0.22 (8 s each), turn_l90 and turn_r90 (12 s each), move_turn 0.22 for 8 s.
The terrain is `chests=10,walls=10` at site d 0.6 to 1, with 80 s episodes and spawn yaw 0. Each moving hold covers
about 2 m. The chests are centred 2.4 to 4.2 m from the spawn and the walls are at 2.6 to 3.4 m
(`site_terrains.py:47-50, 157-161`). The legs reach 1.18 m in x and 1.99 m in y (`fk_reach.json` toe_envelope).

| commanded path (cmd integrated from the spawn) | pilot es1 | T* es1 | T* es2 |
|---|---|---|---|
| passes within 1.2 m of a blocker cell | 0.937 | 0.937 | 0.912 |
| passes within 0.6 m | 0.758 | 0.758 | 0.736 |
| min distance, p50 | 0.23 m | 0.23 m | 0.08 m |

Source: `blk_path_diag.json`.

So a policy that obeys the commands contacts a blocker in about 90 % of episodes: knee contact begins with the root
about 1.1 m from the face. That is exactly the observed rate. Meeting the 0.10 line requires refusing the command
(stopping or veering) in about 85 % of episodes. Nothing in the eval rewards that. In training, the incentive to stop
is weak, because of four things.

**(a) The slack predicate is off at the moment of contact.** It probes only beyond the leg envelope: from
`r_env(φ) + 0.1` to `r_env(φ) + 0.6` along the command, at ±0.4 m lateral offsets (`site_task_math.py:72-85, 164-203`).
That is 1.53 to 2.03 m ahead for a forward command and 2.34 to 2.84 m for a lateral one. But every first crash happens
with the root closer than 1.53 m (`first_root_dist_lt_slack_probe_start_fwd` = 1.0 in all rows). Once the robot is that
close, the probes have passed over a thin wall (0.20 m thick) or most chests. "Blocked" switches off and the full
tracking target comes back at exactly the contact distance. These rates come from replaying the predicate on the eval
command and trajectories (`blk_path_diag.json`, `blk_crash_diag.json`):

| root distance to blocker, while closing with a planar command | blocked share: pilot / T* es1 / T* es2 |
|---|---|
| 0.0 to 0.8 m | 0.07 / 0.10 / 0.08 |
| 0.8 to 1.2 m | 0.21 / 0.22 / 0.24 |
| 1.2 to 1.6 m | 0.28 / 0.29 / 0.36 |
| 1.6 to 2.0 m | 0.34 / 0.34 / 0.44 |
| 2.0 to 2.4 m | 0.11 / 0.10 / 0.11 |
| at the first crash step | 0.13 / 0.16 / 0.20 |
| crash body-steps | 0.06 / 0.08 / 0.07 |
| any blocked step in the 5 s before the first crash | 0.56 / 0.60 / 0.78 |

The slack also never touches the yaw rate or facing (cols ≥ 2). Turning in place next to a blocker, about 23 % of crash
body-steps, is still fully paid by `track_ang_vel_z_exp` (weight 1.0) and `reward_tracking_yaw`.

**(b) Dose vs incentive** (`blk_payoff.json`). This is a static, per-second estimate on the crash steps with a moving
command. It uses track_lin_vel_xy_exp (1.25, std 0.2) plus penalty_tracking_error_l1 (−2.0) plus the blocker term
(−0.5 × links), with the slack as replayed. Yaw, gait and smoothness terms are not modelled.

| | pilot | T* es1 | T* es2 |
|---|---|---|---|
| what the robot did (push and slide) | −0.45 | −0.38 | −0.41 |
| ideal stop | −0.02 | +0.01 | 0.00 |
| blocker term alone | −0.60 | −0.57 | −0.56 |
| links per crash step | 1.17 | 1.13 | 1.13 |
| blocker weight at which stop = push | −0.14 | −0.16 | −0.14 |

- Once in contact, −0.5 already makes stopping the better choice, at about 3.5 times the breakeven weight.
- But the stop decision has to come before contact. There, with the slack off in 66 to 93 % of the closing steps,
  stopping costs the tracking income: about 1.2 per second of a 0.22 to 0.25 m/s command.
- Pushing in costs about 0.6 per second only while in contact (about 15 % of the episode). So refusing the command is
  not clearly favoured.

**(c) Training exposure and magnitude.**

- Blockers get 2 of the 20 terrain columns (chests 0.05 and walls 0.05; `params/env.yaml` sub_terrains), about 10 % of
  envs.
- The fall-aware promotion demotes on any crash (`site_task_math.promotion_site`, BLOCKER class). With a training crash
  fraction of about 0.5, the blocker levels sat at about 1 of 0 to 9 the whole time: chests 1.18 → 1.21 → 0.91 and
  walls 1.19 → 1.18 → 1.29 (first 100 / middle 100 / last 100 its). If the generator follows IsaacLab's
  (row + U) / num_rows convention, that is site d ≈ 0.1 to 0.2. I did not check that convention in this repo. The eval
  row is d 0.6 to 1, with longer and taller walls and more chests, so training never saw eval-like blocker tiles.
- `Episode_Reward/penalty_site_blocker_contact` ran −0.0023 → −0.0045 → −0.0033. `Episode_Reward/track_lin_vel_xy_exp`
  ran 0.50 → 0.77 → 0.78. Isaac Lab divides the episode sum by max_episode_length_s, 40 s here (`reward_manager.py:120`).
  So per blocker-tile episode the term is about −1.3, against about +31 of tracking: about 4 %. This assumes a 10 %
  blocker-env share and is an estimate.
- On the eval row the term would be −6.2 per crash episode (620 link-steps × 0.5 × 0.02), against about 70 of
  tracking.

**(d) The term was active, but did not move behaviour.**

- `site_crash_frac/chests` went 0.35 → 0.57 → 0.55 and `site_crash_frac/walls` 0.39 → 0.48 → 0.47. Neither fell.
  This is confounded with longer episodes: mean episode length went 787 → 1597 → 1514 steps, and the first 100 its
  include the cold-start short episodes.
- `reward_collision` went −0.0022 → −0.0092 → −0.0040.
- The learning rate is low: `Loss/learning_rate` 1.24e-5 and `PPO/lr_applied` 2.0e-5 over the last 100 its.
- On the eval row, pilot vs T* es1 paired per episode (same terrain, env seed 1): crash steps per episode −42 ± 32 (SE).
  86 episodes crash in both, 1 in the pilot only, 0 in T* only, and 8 in neither.
- Every distribution (body share, force, timing, hold) matches T* within the es1 vs es2 spread. Two thousand
  warm-started iterations left the blocker behaviour unchanged.

**Slack telemetry.** There is no tfevents tag for whether the slack engaged in training. The run logs only
`site_crash_frac`, `site_promote` / `site_demote` and `site_level` for the blocker kinds; `block_steps_mean` is the
legacy feet-over-block counter and unrelated (`omni_exposure.py:210`). So whether the slack engaged in training was not
checked directly. The eval-geometry replay above is the only evidence: 6 to 8 % of crash body-steps are "blocked".

**Perception is not the bottleneck for these contacts.** The v1 scan spans x −1.2 to 1.2 m and y −1.7 to 1.6 m in the
body-yaw frame (`obs_layout.scan_grid_points("v1")`). The crash links sit at |y| ≤ 1.39 m and |x| ≤ 0.86 m. At the
first crash, a v1 ray lies on a blocker cell in 98 / 98 / 100 % of episodes. In the 0.5 s before, it is 99 / 97 / 100 %
(`blk_geom_diag.json`). The blocker is in the scan. The policy either does not use it (STOP-1 saliency contrast is
about 1.0 for both policies) or has no reason to.

## 4. What step 8 would inherit

Step 8 is a from-scratch rebuild on obs layout v2 with the same task doses. It inherits all of section 3 unchanged:
the slack geometry (probes only beyond the envelope, yaw untouched), BLOCKER_W −0.5, reward_collision without the
tibia, the crash-demoting blocker promotion (levels stuck at about 1, d ≈ 0.1 to 0.2), 2 of 20 columns, and the eval
schedule that drives into the blocker band in about 92 % of episodes.

v2 fixes the slicing bug and widens the scan to ±1.65 × ±2.25 m at 0.15 m. Those changes affect how well the scan can
be used, not whether there is a reason to stop. v1 already covered every contact point. Expect the rebuild's blocker
row to land near 0.8 to 0.9 again, and gate e (≤ 0.10 absolute, ≤ T* + max(0.04, 2 SE)) to fail on the absolute line.
That is a prediction, not a measurement. Spending 11000 iterations (about 6.6 GPU-h at the pilot's 2.15 s/it) without
changing the blocker task is unlikely to move gate e.

## 5. Candidate fixes, ranked

1. **Fix the slack geometry, including yaw.**
   - Change: "blocked" = a blocker cell inside the swept corridor from the chassis edge out to r_env + 0.6 along the
     command. The corridor's half-width should cover the knee line (about 1.2 to 1.4 m perpendicular to the command,
     since contacts sit at |y| ≈ 1.1 m), not ±0.4 m. Also zero the yaw-rate target (hold the facing) while a blocker
     cell is within the leg envelope + 0.25 m. Keep the target at zero while the condition holds, so that it never
     switches back on at contact distance.
   - Touches product code: yes (`site_task_math.blocked_probe_points` / `blocked_from_kinds`, `site_rewards`, the W5
     unit tests), plus a yaw twin in the slack swap set.
   - Expected effect: the replayed blocked share at crash steps rises from 0.06–0.08 toward ~1. Stopping before
     contact then stops costing tracking income, which removes the incentive gap in §3(b).
   - Cost: about half a day of code and tests. Then the offline replay gate on T*'s blocker rows (CPU, the
     `blk_path_diag.py` / `blk_payoff.py` logic) before any GPU. A code_sha re-pin at this milestone.
2. **Raise the dose, and extend reward_collision to the tibia, together with fix 1.**
   - Change: BLOCKER_W from −0.5 to about −1.0 to −2.0. Breakeven at contact is about −0.15. The larger margin is
     there to beat the pre-contact tracking loss wherever the slack is still imperfect. Alternatively, make a chassis or
     femur blocker crash terminate the episode.
   - Touches product code: the dose is an env knob only; the termination would be code.
   - Expected effect: stronger contact aversion. On its own, without fix 1, it only makes stopping AT contact pay
     more, so its effect alone is uncertain.
   - Cost: free (knob) or small (termination). It must pass the replay gate first.
3. **Exposure and curriculum.**
   - Change: give blockers more columns, or uncouple blocker difficulty from crash-gated promotion, so that training
     reaches eval-like tiles. Options: a fixed site d of 0.6 to 1 for the chests and walls columns, or promote blockers
     on "not failed" with crash as a separate down rule at a gentler threshold. Today the levels sit at about 1 and
     training tiles are about d 0.1 to 0.2 against eval d 0.6 to 1.
   - Touches product code: mix and difficulty knobs exist; a promotion-rule change is code.
   - Expected effect: training samples that resemble the gate row. More columns take share from the other kinds.
   - Cost: cheap as knobs; a promotion-rule change is code plus a re-freeze decision.
4. **Measurement (report-only, no change to gate e).**
   - Change: report crash by body group, separate turning holds from moving holds, and add a link-capsule distance
     test for the tibia (the origin test undercounts). Keep 50 N: the rate is insensitive up to 300 N.
   - Touches product code: no; read-out and attribution only, which are hash-pinned and would need re-pinning.
   - Expected effect: none on pass/fail. Excluding the tibia still gives 0.54 to 0.63.
   - Cost: small.
5. **Decide the definition for the user.**
   - Question: is a knee or tibia pressed against a wall a "crash"? The PLAN says yes. The crash itself is real, so
     redefining it cannot pass gate e. The decision matters only for which term gets weight (tibia in
     reward_collision or not).
   - Cost: the user's call, no compute.

Recommendation: do not launch step 8 with the current blocker terms. Fix 1, plus the dose from fix 2, plus a training
blocker-difficulty range that reaches d 0.6 to 1 (fix 3) are the minimum. Run all three through the offline replay gate
on T*'s blocker rows first. If the user wants step 8 now, record that gate e is expected to fail.

## Scripts and outputs (all under `results/stop1/diag/`)

| script | output | what |
|---|---|---|
| `scripts/blk_tf_tags.py` | `blk_tf.json` | every tfevents scalar of the pilot run: first / middle / last 100 mean, min, max |
| `scripts/blk_crash_diag.py` | `blk_crash_diag.json` | per-episode and per-body-step crash decomposition: group, force, z vs blocker top and floor, hold, speed, command, slack state, first crash, threshold sensitivity, ground control. Asserts identity with `attribution.crash_attribution` |
| `scripts/blk_geom_diag.py` | `blk_geom_diag.json` | body-frame contact positions, per-leg counts, v1 / v2 scan visibility at and before the first crash, distance of the "far" high-force contacts |
| `scripts/blk_path_diag.py` | `blk_path_diag.json` | commanded vs actual path proximity to blockers, slack share by distance band, paired pilot vs T* |
| `scripts/blk_payoff.py` | `blk_payoff.json` | per-second planar-term plus blocker-term value at crash steps: push vs stop, and the breakeven weight |

Run each with `CUDA_VISIBLE_DEVICES= PYTHONPATH=<worktree>/parkour/parkour_tasks:<worktree>/parkour
/home/nickmagus/krabby/isaac_venv/bin/python <script>`, CPU only.

Not checked:
- slack engagement inside training (no tag exists);
- why right-side tibias dominate;
- the exact generator difficulty to site d mapping for training rows;
- yaw-term values at crash steps.
