# Adversarial verification of `blockers.md` (STOP-1 diag, question B)

CPU only. Nothing outside `results/stop1/diag/` was written; no product code, campaign script, threshold or CHARTER
was touched. Every number below was re-derived by the scripts in `scripts/blk_verify_*.py` (outputs
`blk_verify_rows.json`, `blk_verify_tf.json`, `blk_verify_side.json`) from the raw rows, the pilot tfevents and the
code, WITHOUT calling `site_task_math` (the crash test, dilation, chassis points, slack probe geometry, commanded-path
integration and payoff arithmetic were re-implemented from the documented formulas) and without reading the other
agent's JSON. `attribution.py` was used only for the episode loader, the world-to-pixel lookup and the official
`crash_attribution` as an identity target.

Rows: pilot es1 `SITE7_pilot/site_blockers__omni/seed001/2026-10-29_08-46-29`, T* es1
`SITE6_tstar/.../seed001/2026-10-29_05-14-56`, T* es2 `SITE6_tstar/.../seed002/2026-10-29_05-20-42`.

## 0. Sanity checks that the measurement chain is sound

- **Identity with gate e.** My re-implemented per-episode crash flag and crash-step count equal
  `attribution.crash_attribution` on every episode of all three rows (`mismatch_vs_official = []`).
- **Raster alignment.** Height field (`layers.npz` x `vs`) sampled at the raw `foot_pos_w` vs the harness's own
  `terrain_z`: |err| p50 3.6 mm, p99 19 mm, max 42 mm over 1.9 M foot-steps per row (roughness 0.02 m). The kind
  raster is where the terrain is.
- **Command frame.** `cmd_applied` is the body-frame command: in `move_turn` (world dir 0, heading mean 0.39 rad)
  it reads (0.199, -0.083) = world (0.215, 0); in `lat_l` (0, 0.22) with body velocity (0.002, 0.17). So the slack
  replay and the commanded-path integration (cmd rotated by the actual heading) are in the right frame.
- **Recorder** (`scripts/site_rec.py:183-187`): `f_xy = |net_forces_w_history[:, 0, nf_ids, :2]|` float16, link
  origins float32, read before `env.step`; 19 non-foot bodies by name (`meta.json` `non_foot_bodies`). Net force =
  all contacts summed (ground, blocker, anything), as the report says.
- **Official rates reproduced**: pilot 0.916, T* es1 0.905 (`stop1_read.json:286,301`), T* es2 0.901 (91 live).
  The step-0 deaths are env 13, 22, 27, 28, 78 in both es1 arms (`scenario_metrics.json`, n_steps 1, reason `fall`);
  why they die at step 1 was not checked.

## 1. Claim-by-claim

| # | claim | verdict | my numbers (pilot / T* es1 / T* es2) |
|---|---|---|---|
| 1 | real sustained high-force contact; not spawn / threshold / ground | **confirmed** | no first crash in stand or prologue (0/0/0); min spawn link-to-blocker 0.80 / 0.80 / 0.51 m; episode rate at 50/100/300/1000 N = .916/.916/.916/.884, .905/.905/.895/.884, .901/.890/.868/.846; crash body-step force p50 512 / 572 / 591 N; far-from-blocker |F_xy|>50 N rate 0.46 / 0.29 / 0.31 % vs near 32.6 / 32.9 / 33.4 %; field_light p99 = 0 N (`stop0_read.json:1957`) |
| 2 | ~85 % tibia, episode rate excl. tibia 0.54-0.63, chassis-only 0.20-0.26 | **confirmed** | tibia share 0.855 / 0.836 / 0.822; excl. tibia 0.632 / 0.621 / 0.538; chassis 0.211 / 0.263 / 0.198; tibia z 0.52-0.69 m above floor, 0.44-1.35 m below the local top; tibia body-frame \|y\| p50 1.10-1.11 m. Right-side dominance resolved: the `*R_*` tibias sit at body **+y** (FR_Tibia y = +1.15 m, FL -1.11 m in the heading frame), i.e. the +y side LEADS in `lat_l`/`diag`; the "right" legs are simply the leading legs (first-crash tibias in lat_l: 35 R : 0 L, 31 : 2, 37 : 9). Naming, not a mirror bug. |
| 3 | walks in at command speed, keeps pushing | **confirmed** | crash steps per crash episode p50 457 / 544 / 522 (13-15 % of the episode); speed 0.5 s before the first crash 0.22-0.23 m/s vs cmd 0.22-0.25; stopped before first crash 2.3 / 1.2 / 2.4 %; root closing at first crash 72 / 83 / 82 % (report: 75-84, slightly high for the pilot); during crash body-steps v_along_cmd p50 0.046 m/s and root speed < 0.05 in 18-20 % (stalled by the wall, still 500 N); first crash t p50 24.1 / 21.9 / 22.0 s; first hold lat_l 38 / 34 / 46; turn-hold (zero planar cmd) share of crash body-steps 0.22 / 0.24 / 0.24. Contact-run counts (28-30) not recomputed. |
| 4 | schedule forces contact; path within 1.2 m in 91-94 % | **confirmed, and strengthened** | commanded-path min distance <= 1.2 m: 0.937 / 0.937 / 0.912; <= 0.6 m: 0.758 / 0.758 / 0.736; p50 0.23 / 0.23 / 0.08 m. Geometry predicts the outcome: crash rate 0.96 / 0.96 / 0.96 when the commanded path comes within 1.2 m and **0 / 4, 0 / 4, 0 / 5** when it stays beyond 1.45 m; the 8-9 non-crash episodes have path min p50 1.44-1.55 m. Chest radii 2.4-4.2, walls 2.6-3.4 (`site_terrains.py:153-158`). |
| 5 | slack mostly off at contact distance; yaw never slackened | **confirmed** | my own probe replay: r_env 1.43 (fwd) / 2.24 (lat), probes +0.1..+0.6 m, +-0.4 m lateral (`site_task_math.py:72-85,164-203`); blocked share at crash body-steps 0.063 / 0.079 / 0.075; at the first crash 0.13 / 0.16 / 0.20; root closer than the first probe at every first crash (1.0 / 1.0 / 1.0); blocked share while closing by band 0-0.8: .07/.10/.08, 0.8-1.2: .21/.22/.24, 1.2-1.6: .28/.29/.36, 1.6-2.0: .34/.34/.44, 2.0-2.4: .11/.10/.11. `effective_command` only replaces cols 0-1 (`site_rewards.py:235-242`); `BLOCKED_MIN_SPEED` 0.05 makes turn holds unslackable. |
| 6 | breakeven ~-0.15 at contact; stop costs ~1.2/s pre-contact; exposure small; term ~4 % of tracking | **partly** | breakeven -0.144 / -0.156 / -0.137 (confirmed); push-as-done -0.45 / -0.38 / -0.41 vs ideal stop -0.02 / +0.01 / 0.00 per s (confirmed, same model: 1.25 exp(-e^2/0.04) - 2.0 e - 0.5 nb; weights `env.yaml:1548-1553, 2897-2901`, L1 -2.0 is the phase default `crab_hex_omni_phases.py:225`). Pre-contact stop cost is **1.32 / s at 0.22 and 1.49 / s at 0.25** (report says ~1.2; understated). Blocker columns 2 of 20 (`env.yaml:846,892`). Difficulty mapping now CHECKED: IsaacLab `terrain_generator.py:259-261` gives d_gen = 0.2 + 0.8 (row + U)/10, `site_difficulty` (`site_terrains.py:212-221`) gives d_site = (d_gen - 0.2)/0.8 -> **level 1 = site d 0.1-0.2**: chests 4-5 boxes 0.66-0.72 m, walls 2 segments 1.3-1.6 m long 0.92-1.04 m high, vs eval d 0.6-1 (my eval raster: chest tops 0.94-1.20 m, walls 1.58-1.96 m, 6-7 chests, 3-4 walls). Episode_Reward last-100 means: blocker -0.0033, track_lin_vel_xy_exp 0.779 (`blk_verify_tf.json`); the "4 % per blocker episode" needs the 10 % env-share assumption, which is reasonable but unlogged. |
| 7 | term active but no effect; no slack telemetry | **confirmed** | `site_crash_frac/chests` 0.354 -> 0.572 -> 0.551, walls 0.387 -> 0.482 -> 0.472; `Train/mean_episode_length` 787 -> 1597 -> 1514; `Loss/learning_rate` 1.24e-5, `PPO/lr_applied` 2.08e-5 (last 100); paired crash steps pilot - T* es1 = -41.7 +- 32.3 SE, 86 both / 1 pilot-only / 0 T*-only / 8 neither; 252 scalar tags, none containing slack / blocked. "LR is low" is relative to nothing (T*'s own schedule not checked). |
| 8 | reward_collision covers body/Hip/Femur, not the tibia | **confirmed** | pilot `env.yaml:2195-2224` weight -2.0; T*'s own `params/env.yaml:1703-1706` same body list; `rewards.py:848-856` counts bodies with \|F\| > 0.1 N. Note what this implies (see §2). |
| 9 | perception not the limiter: v1 sees the blocker at contact | **partly** | v1 extent x +-1.2, y -1.7..+1.6 (`obs_layout.py:67`); the crash links sit inside it, so the blocker IS in the scan at contact (the 0.98-1.00 ray-on-cell figure was not recomputed; it follows from the extents). BUT the slack trigger is NOT in the scan (§2.1): perception is the limiter for the one mechanism that was supposed to pay for stopping. |
| 10 | origin-based near test undercounts, never overcounts | **confirmed** | of the "far" \|F_xy\| > 50 N body-steps, 27 / 43 / 44 % are within 0.5 m of a blocker cell. Overcount from ground: far rate 0.3-0.5 %, so at most ~2-3 % of the 32-33 % near rate. |

## 2. What the report missed

### 2.1 The slack is unobservable under v1 and mostly under v2 (changes the fix ordering)

The report concludes "perception is not the limiter" and ranks the slack-geometry fix first. Both are incomplete:
at every eval step where the slack predicate is TRUE, I rotated the triggering probe points into the body frame and
asked whether they fall inside the scan footprint:

| | blocked steps | trigger inside v1 (x +-1.2, y -1.7..1.6) | trigger inside v2 (x +-1.65, y +-2.25) |
|---|---|---|---|
| pilot es1 | 25706 | **3.1 %** | 37.2 % |
| T* es1 | 25679 | **5.6 %** | 39.8 % |
| T* es2 | 27301 | **3.9 %** | 39.4 % |

(`blk_verify_side.json`.) The probes start at r_env + 0.1 = 1.53 m ahead / 2.34 m lateral, beyond the v1 scan
(1.2 / 1.7 m) and, laterally, beyond v2 (2.25 m). So in the pilot's training the only moments at which standing
still was paid in full were moments at which the blocker was invisible to the policy; by the time the blocker enters
the scan the slack is off again. There is no observable state in which stopping pays, so the slack could not have
been learned under v1 even with perfect credit assignment, and the from-scratch v2 chain would still have ~60 % of
its blocked steps invisible (all lateral approaches). This is a stronger statement than "the probes are beyond the
envelope": the fix must put the blocked predicate INSIDE the scan footprint (or extend the scan to the probe
distance), and latch it; v2 alone does not do that.

### 2.2 A per-contact penalty alone has already been tried, at 4x the dose, and did not produce stopping

`reward_collision` (-2.0 per body in contact, any surface, `env.yaml:2195`) covers the femur and chassis and was in
T*'s own 26 k-iteration training (T* `env.yaml:1703-1706`; F19's env had `KRABBY_FIELD_EDGES=wall`, so wall
contact existed in training, though whether T* pushed into those walls was not checked). Yet femur-blocker contact
occurs in 58 / 56 / 44 % of blocker episodes and chassis contact in 21 / 26 / 20 %, with the femur at the same
500 N-class forces. A contact penalty four times larger than `KRABBY_SITE_BLOCKER_W` on a body that is in the scan
did not stop the robot walking into walls when tracking pays for the approach. The report's fix 2 ("raise the dose to
-1 to -2, or add the tibia to reward_collision") should be expected to fail on its own; the report says "uncertain",
which is too generous.

### 2.3 The slack window is a few seconds per approach even with perfect perception

The blocked window is PROBE_DEPTH 0.6 m plus the blocker's thickness along the command (0.2 m wall, 0.6-0.8 m chest):
0.8-1.4 m, i.e. 3.5-6 s at 0.22 m/s. A policy that stopped the moment the slack switched on would be paid for
standing for those seconds and then taxed 1.3-1.5 / s again for the rest of the 8 s hold (the blocker is still there,
the probes have passed it). Nothing in the design yields sustained "stand here" income. The report's fix 1 includes
"latch", which addresses this, but the report does not say that without the latch the current design cannot pay for
a stop of any useful duration.

### 2.4 Gate e's absolute line is a "refuse the command" test under this manifest row

Confirmed from the geometry (claim 4): with the commanded path within 1.2 m of a blocker in 91-94 % of episodes and
a crash in 96 % of those, the 10 % line can be met only by a policy that stops in ~85 % of episodes. That is what
the PLAN wants (PLAN.md:101 "don't crash; stopping is acceptable"), but the row runs `field_hard__omni`'s schedule
(`scenarios_site.yaml:543-600`), frozen at STOP 0, so the gate as frozen does not separate "avoids avoidable crashes"
from "refuses every command near a blocker". The user should decide this explicitly before step 8; the report puts
it under "user decision on the definition" (tibia or not), which is the smaller question.

### 2.5 Minor corrections

- Pre-contact stop cost is 1.32-1.49 / s (planar terms only), not ~1.2.
- Right-side dominance is the naming convention (`*R_*` legs are at body +y, the leading side in lat_l / diag), not
  an open question.
- The difficulty convention the report assumed is correct (checked, §1 row 6).
- Root closing at the first crash is 72 % for the pilot (report 75-84 %).

## 3. Corrected cause

The ~90 % blocker crash rate is real: both policies follow the eval schedule, whose commanded path passes within 1.2 m
of a chest or wall in 91-94 % of episodes, and they drive the leading knees (85 % tibia, 500-600 N, 13-15 % of the
episode) into the blocker and keep pushing. The pilot could not learn otherwise because the only income for stopping,
the blocked-path slack, (i) is ON only while the blocker is 1.5-2.8 m away, outside the v1 scan (3-6 % of blocked
steps have the trigger in view) and OFF by the time the blocker is visible and in contact, (ii) lasts a few seconds per
approach, (iii) never covers turn holds, and (iv) was exercised only on 2 of 20 columns stuck at site d 0.1-0.2 by the
crash-demoting promotion, while a four-times-larger contact penalty on the femur and chassis in T*'s own training
already failed to produce stopping. Step 8 (v2, same terms) inherits all of this: v2 brings ~40 % of blocked steps
into view (forward approaches only), so gate e should be expected to fail unless the slack predicate is moved inside
the scan, latched, and extended to yaw, and training reaches eval-like blocker tiles.

## 4. Not checked

- Why env 13/22/27/28/78 die at step 1 in es1 (both arms) and the 9 in es2.
- Contact-run counts and longest runs (report: 28-30 runs, ~2 s).
- The v1 ray-on-blocker-cell figure at the first crash (0.98-1.00); the extents make it near-certain.
- T*'s own LR schedule (so "LR is low" is unanchored).
- Whether T* ever pushed into field-edge walls in its own training.
- Yaw, gait and smoothness terms at crash steps (the payoff model is planar + blocker only).
