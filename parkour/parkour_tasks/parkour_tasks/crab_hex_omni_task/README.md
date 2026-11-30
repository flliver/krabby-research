# Crab hexapod omnidirectional-walk task (`crab_hex_omni_task`)

The **omnidirectional sibling** of [`crab_hex_forward_task`](../crab_hex_forward_task/README.md)
and [`crab_hex_sideways_task`](../crab_hex_sideways_task/README.md): the same robot, the same
plant (A15+B, `assets/crab.usda`), and the same MDP terms, but travel and facing are two
INDEPENDENT world-frame commands instead of one body-frame axis. Command 1 is a **world** travel
direction with a direction-scaled speed cap; command 2 is an **absolute world heading** to face.
Four command-regime slots are sampled: **stand / move / turn / move+turn**. The obstacle course is
a **ring** of randomly placed blocks around the spawn (a clear central disc, then an annulus of
bars and slabs) instead of a corridor. This package is a thin subclass of the forward package's
config classes, exactly like the sideways task: it reuses `crab_hex_forward_task/mdp/*` unchanged
and re-declares only the cfg-valued attributes that need world-frame commands. See
`docs/crab-hex-forward-policy-config.md` for the shared reference and the delta table below for
exactly what differs.

Nothing about the *policy* has changed on purpose beyond what the facing half requires — reward
weights, terrain/curriculum knobs (besides the ring geometry), PPO hyper-parameters, terminations
and the 18-channel action space are the forward recipe (verified by an Isaac config-delta test;
see `tests/integration/test_crab_hex_omni_configs.py`). Since the Task 4 pipeline
(2026-10-16) the task also has a 4-camera depth student (`Isaac-Crab-Hex-Omni-Student-v0` / `-Student-Play-v0`,
runner `crab_hex_omni_student`); the student of record is `policy/h19_11_student` (PICK; camera use not tested,
followup `camera_use_unverified`).

## Policy of record (H19 on the measured-leg plant A15+B_hw1124, bake approved 2026-11-30)

**Plant:** `A15+B_hw1124` -- the 194 lb A15+B body with the leg measured on the robot on 2026-11-24 (fitted hip
linkage, femur-mounted knee, YH8-523D 500 N actuators; 159.3 kg). It is NOT the main asset: every play, eval or export
sets `KRABBY_PLANT=A15+B_hw1124` in its own command env (the commands below do), which the config package expands at
import into `KRABBY_LEG_GEOMETRY=hw_2026_11_24`, `KRABBY_HIP_ACTUATOR=yh8_500`, `KRABBY_HEX_SPAWN_Z=0.940` and the hw1124
variant USD; never export those keys globally. Leaving the plant unset is SILENT: the head loads and walks the legacy
robot. This plant exists only on this branch (`robot-stand-network-retrain`); merging needs the default-plant-mass
decision and a Task 4 relock (followup `hw1124_merge`).

**Current head:** TDR = `policy/h19_10_p3c_rodspeed_dr/model_31990.pt` (seed 19; H19_TDR_s19 `model_31990`): T*
(`policy/h19_9_p3c_payload270/model_28991.pt`, payload 0-270 kg, stable at every level to 270 kg on the sim plant)
fine-tuned for 3000 iterations with per-env rod-slew domain randomization (`KRABBY_DR_ROD_SPEED=0.6:1.35:12000`;
TRAINING-only, never set in play, eval or deploy). The whole lineage was retrained from scratch on the new plant by the
hw1124 campaign ([`experiments/2026-11-25_hw1124_full_retrain/`](experiments/2026-11-25_hw1124_full_retrain/REPORT.md):
`REPORT.md`, `BAKE_PLAN.md`, `CHARTER.md`, `PLAN.md`), running the Task 4 pipeline
([`experiments/2026-10-16_task4_pipeline/`](experiments/2026-10-16_task4_pipeline/README.md)) as chain H19 and then
the rod-speed DR, rough-terrain, student and stand recipes of the campaigns since. Every number, sha256 and eval stamp
is in [`policy/README.md`](policy/README.md) (generated from [`policy/manifest.yaml`](policy/manifest.yaml)); this
section does not restate them.

- **Per-phase heads:** phase 1 `h19_5_c6x_clockfree/model_14995.pt`, phase 2 `h19_6_p2a_field/model_19994.pt`,
  payload `h19_10_p3c_rodspeed_dr/model_31990.pt` (= current; it resumes from T* = `h19_9_p3c_payload270/model_28991.pt`,
  a live stage, as are s1 .. p3b).
- **Depth student:** `policy/h19_11_student/` (kind `distill`, PICK = H19_ST_s19 `model_35000`, distilled from TDR for
  5000 iterations on the wall field): the folder holds the ONNX export only (`policy.onnx` + `depth_latest.onnx` +
  `omni_student_io.json`); the 122 MB `.pt` stays in `parkour/logs/` and is cited by sha256, as C1S's, c31000's and
  F19's were. `omni_student_io.json` is byte-identical to theirs, so a Jetson host only swaps the two ONNX files. Its
  camera use is not tested (followup `camera_use_unverified`).
- **Stand network of record:** `policy/h19_stand_net/model_5000.pt` (SH_HW, warm-started from SN_HW = `model_4000.pt`
  in the same folder), a second policy routed on stand holds beside TDR, whose frozen estimator both stand nets carry
  (so TDR, not T*, is the walker of record). Both gates PASS (SN 35 / 35, SH 101 / 101) after a reader-key fix
  (de0f0ab3: the queue's first reads HALTed on two missing-clause lines per head, not on a fall); the body-height
  controls sit knife-edge on 3 of 4 cells. Heights are this plant's (settled 0.9134 m, range 0.602-1.289 m).
- **Recipe (one line):** the Task 4 pipeline runs s1 -> c4 -> c5 -> c6 -> c6x -> p2a -> p3a (0-90 kg) -> p3b (0-180
  kg) -> p3c (0-270 kg) = T* on `A15+B_hw1124` (overlays key for key F19's); then 3000 more iterations with
  `KRABBY_DR_ROD_SPEED` = TDR; the rough-terrain stage found no candidate (both regressed: no RT walker), so
  `distill.sh` ran from TDR for the student (PICK selected) and `sn_dagger` / `sh_dagger` beside TDR for the stand nets.
- **Why (the user's "Yes, bake", campaign `REPORT.md` sections 1-3):** the record's nets run unchanged on this plant
  lose to the new ones on every row compared: PICK vs C1S field_hard 0.961 vs 0.884 and x0.7 rod speed at 90 kg 0.995 vs
  0.715; TDR vs c1 0.945 vs 0.8975 and 1.000 vs 0.640; on the terrain screen PICK 0.475 / 0.85 vs C1S 0.195 / 0.595
  (slopes b3 / ledge_down b2 success); the stand stack 101 / 101 vs 99 / 101.
- **Disclosed costs:** one training seed per network; FORCE-FREE sim (rod loads 4-16 x the 500 N rating; force-aware
  training waits on the MEAS f1 bench test, followup `force_free_rods`) -- this is the sim reference for the measured
  leg, not a hardware release; TDR's G1 FAIL-REGRESSION (side / diag / turn tracking 2.5-7 % slower than T*, accepted);
  no rough-terrain walker (followup `no_rt_walker_hw1124`); thresholds v1.2 calibrated on the legacy plant; camera use
  untested.
- **Play / eval / deploy contract:** stock rows (suite, field, ring, walkstop, stand) run the 31-key env (the record's
  27 keys with `KRABBY_PLANT=A15+B_hw1124`, plus the 4 keys it expands to). Rough-terrain kind rows (the RT screen and
  the student terrain read) run their own env (`obs_contract.kind_rows`: the campaign's
  `results/H19/rt/manifests/envs/rt_kind_eval.env` plus the row's block from the rough-terrain campaign's
  `manifests/scenarios_rt.yaml`). No head here trained with `KRABBY_RT_FRICTION` or the site geometry.

**Superseded (files kept):** the rough-terrain record (bake approved 2026-11-14; the policy of record until 2026-11-30,
on the legacy plant A15+B): its walker lineage `policy/f19_1_s1` .. `policy/f19_8_p3b_payload180`,
`policy/rsd_9_p3b_rodspeed_dr` and `policy/rt_11_p3b_rough` (c1), its student `policy/rt_12_student/` (C1S) and its stand
nets `policy/rt_stand_net/` (SH_RT / SN_RT) all stay in place (manifest `superseded:` F19_RT, a lineage entry with its
stage blocks and observation contract verbatim, RT_student, SH_RT, SN_RT). Before it the rod-speed DR pairing
(2026-11-09: `policy/rsd_10_student/`, `policy/rsd_stand_net/`) and F19 (2026-10-24: `policy/f19_9_student/`,
`policy/f19_stand_net/`); earlier still the seed-18 lineage S1 s18 (`policy/1_fb6k` .. `policy/6_p2a_field`) and the
stand nets SH_T17 / A-mask s17 (`policy/stand_net/`); all stay in the folder under the manifest's `superseded:` entries;
W (2026-09-25) is recorded there with its files in git history.

**Observation contract:** every head of record from c6x on (H19's c6x .. TDR and PICK) was trained with
`KRABBY_OMNI_CLOCK_HIDE=1` (clock columns zeroed on every frame) — any play, eval or export must set it too, or the
head is fed an out-of-distribution live clock. Every stage trained the soft std: without `KRABBY_STD_PARAM=soft` the
checkpoint does not load (a loud `RuntimeError`, `std` vs `std_raw`), and without
`KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25` lateral commands are silently capped at 0.25 m/s. Full contract (width,
exact columns, the rest of the carried eval env, the plant keys) in `policy/README.md`'s Observation contract section.
Training-only keys (field geometry, DIFF, promotion, PHASEOUT, action_rate, the payload knobs, the rod-speed DR
`KRABBY_DR_ROD_SPEED`, the site geometry `KRABBY_SITE_*`, `KRABBY_RT_FRICTION`) are not policy inputs and are not
carried; to view a head on the wall field, add the `field_env` block of the `h19_6_p2a_field` stage in the manifest in
place of `KRABBY_FLAT_TERRAIN_GEOM=ring`.

```bash
cd parkour  # from krabby-research/; the full carried env -- KRABBY_FLAT_TERRAIN_GEOM=ring is required by
# every omni process, KRABBY_OMNI_FACING_OBS_CLIP=0.6 is what the heads trained with (class default: no clip)
# and KRABBY_PLANT=A15+B_hw1124 is the plant (unset = the legacy robot, silently)
P=parkour_tasks/parkour_tasks/crab_hex_omni_task
env \
  KRABBY_OMNI_CLOCK_HIDE=1 \
  KRABBY_ACTION_LPF_HZ=0 \
  KRABBY_ACTION_LPF_OBS=0 \
  KRABBY_FLAT_TERRAIN_GEOM=ring \
  KRABBY_INIT_STD=0.8 \
  KRABBY_OMNI_ANG_VEL_CLIP=0.2 \
  KRABBY_OMNI_ANG_VEL_MAX=0.3 \
  KRABBY_OMNI_CLOCK_TURN_R=1.2 \
  KRABBY_OMNI_CMD_OBS=0 \
  KRABBY_OMNI_COMMAND_FRAME=world \
  KRABBY_OMNI_FACING_OBS_CLIP=0.6 \
  KRABBY_OMNI_FACING_OBS_ENCODING=raw \
  KRABBY_OMNI_RELAY_HYST=0 \
  KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.35:0.25 \
  KRABBY_OMNI_STAND_HOLD=0 \
  KRABBY_OMNI_STAND_OBS=0 \
  KRABBY_OMNI_STAND_PARK=0 \
  KRABBY_OMNI_YAW_RANGE=-3.14159:3.14159 \
  KRABBY_PLANT=A15+B_hw1124 \
  KRABBY_STD_PARAM=soft \
  python scripts/rsl_rl/play.py --task Isaac-Crab-Hex-Omni-Walk-Play-v0 \
  --num_envs 1 --real-time --checkpoint $PWD/$P/policy/h19_10_p3c_rodspeed_dr/model_31990.pt
```

(The same env and command as `policy/README.md`'s play block, plus the two explanatory comment lines after `cd parkour`;
that README also has the exact suite-eval command, the depth-student play command
(`Isaac-Crab-Hex-Omni-Student-Play-v0 --enable_cameras`, the sha-pinned run-file checkpoint) and the stand-network
eval / video commands; for the phase-1 head use `policy/h19_5_c6x_clockfree/model_14995.pt` with the same env.
`play.py` writes `exported_teacher/` next to the checkpoint it loads, which breaks the policy-folder layout test:
copy the checkpoint out of `policy/` before playing it, or delete that folder afterwards.)

**Open follow-ups:** see `policy/README.md` "Open follow-ups" (generated from the manifest's `followups`). At the
F19 bake (the state at T*): `move_turn` is still open and worse at T* (the accepted cost), `stand_march` is resolved
at the controller level by routing `f19_stand_net`, `back_overshoot` is resolved at T*, and F19 added
`camera_use_unverified`, `payload_sim_plant`, `student_checkpoint_not_bundled`, `two_network_export` and the
`stand_*` items. The rod-speed DR bake revised the list for that pairing (its disclosures: K4 at 5 / 6 restore
misses per 800 against a fixed 3, walkstop homing 0.92 / 0.91 against a 0.90 line, bin-1 homing 0.74 / 0.81 (F19:
0.98), one training seed per network, and 180 kg never read for TDR). The rough-terrain bake revised it again for the
current pairing: `back_overshoot` is reopened, and its disclosures (the USER_DECIDES read's PARTIAL slopes gain and
ledge_up regression, the R-tracking overrule at HALT_R, the two stand re-anchors, one seed per network, rigid gravel)
are listed in the campaign's `BAKE_PLAN.md` section 3 item 6 and `REPORT.md` section 5.
The H19 bake (2026-11-30) revised it for the measured-leg lineage: `camera_use_unverified`, `payload_sim_plant`,
`student_checkpoint_not_bundled`, `rod_speed_dr_one_seed` and `walker_stance_height_shift` carry an H19 note, and it
added `no_rt_walker_hw1124`, `g1_tracking_regression`, `force_free_rods`, `thresholds_legacy_plant` and `hw1124_merge`
(the hw1124 campaign's `BAKE_PLAN.md` section 3 item 5, `REPORT.md` section 6).

## Delta from the forward task

| Site | Forward | Omni |
|---|---|---|
| Command | one body-frame axis, heading-P-control steering | `CrabHexOmniCommand`: world travel direction + direction-scaled speed, plus an absolute world facing target; four slots (stand/move/turn/move+turn) |
| Observation slots 5, 8, 9, 10 | `0*delta_yaw`, `0*cmd`, `0*cmd`, `cmd[:,0]` | `cmd wz`, `cmd vx_b`, `cmd vy_b`, `‖cmd_xy‖` (`CrabHexOmniParkourObservations`, width 1149 unchanged) |
| Steering channels (6, 7) / history | forward goal-heading error, zeroed on flat tiles; blanked in history | `wrap(heading_target − heading_w)` on EVERY tile, both channels, **clipped to ±0.6 rad by default** (`facing_obs_clip`, knob `KRABBY_OMNI_FACING_OBS_CLIP`, armed in every preset — see Revision 3 below); kept in history (`ZERO_STEERING_HISTORY = False`) — it is a command the policy must integrate, not a look-ahead to ignore |
| Clock speed | `cmd[:, 0].abs()` | `max(‖cmd_xy‖, r_turn·\|cmd_wz\|)`, `r_turn` (`KRABBY_OMNI_CLOCK_TURN_R`) 1.2 m — an active turn never stalls the clock |
| Five `cmd[:,0]`-only gate sites + two clock-reward sites | the literal `cmd[:,0]` | dispatch through shared `_cmd_gate`/`_clock_cmd_speed` helpers; forward branch = each site's old literal, unchanged **Revision 2 (2026-09-17):** the omni branch of `_cmd_gate` reads the clock speed max(‖cmd_xy‖, r_turn·\|cmd_wz\|), not ‖cmd_xy‖ alone, so a pure turn switches the gait-shaping terms on like translation does — both earlier yaw smokes had stepped in place with them off. |
| Reward twins (same NAMES) | `penalty_lin_vel_y`, `reward_tracking_goal_vel`, `reward_tracking_yaw`, `reward_obstacle_clearance` | `penalty_cross_command_vel_l2` (velocity across the commanded direction, gated `‖cmd‖>0.12`, weight −3.0), `reward_tracking_command_vel_on_obstacle` (world progress along the commanded direction, obstacle-masked), `reward_facing_exp` = `exp(−\|wrap(heading_target−heading_w)\|)` on every tile no gate (`KRABBY_YAW_W` 0.2 **from 1c**, 0 in 1a/1b), `reward_obstacle_clearance_omni` (lift-and-cross bonus read along the commanded direction) |
| Reward ADDED (the 36th name) | — | `reward_yaw_progress` = `clip(wz_b·sign(cmd_wz), ±ang_vel_max)`, gated `cmd_wz ≠ 0`, weight 1.0 (`KRABBY_YAW_PROGRESS_W`, armed in every window) — the rotational twin of `reward_forward_progress_along_command`: dense, SIGNED income for rotating the way the turn was commanded. Added 2026-09-17 after the yaw-capability smoke stood, stepped in place and rotated the **wrong way** (see [The turning fix](#the-turning-fix)) |
| Reward ADDED (the 37th name, **default-off**) | — | `reward_facing_turn` = `reward_facing_exp × (slot_id >= SLOT_TURN)` — the facing settle bonus on the turn and move+turn slots only, exactly 0 on every translation row. **Weight 0.0 in the class body and set by no preset**; armed per run by `KRABBY_OMNI_FACING_TURN_W` (candidate C4 of the 2026-09-19 ladder). See "The facing/tracking ladder levers" |
| Command sampler (optional) | slot mix + one direction band | + an optional TYPE POOL, `KRABBY_OMNI_CMD_POOL` / `cmd_pool` — twelve named command types projected onto the same four slots, with per-type `ang_scale` / `speed_scale`. `None` by default and bitwise-inert; see "The command pool" |
| `track_ang_vel_z_exp` std | 0.5 | class body 0.15 (plan D4: gradient at 0.15–0.3 rad/s), but **every preset sets `KRABBY_OMNI_ANG_VEL_STD=0.5` — back to the forward value** (Revision 4, 2026-09-18; the tight kernel taxed gait wobble on the 88 % of steps that command no turn) |
| Termination | `terminate_episode` (course-goal cutoff) | `terminate_episode_no_goals` (roll/pitch/height/timeout only — the ring's sector anchors never advance) |
| Mirror-symmetry | 1 image (L/R only) | **4 images**: `identity, M_y (L/R), M_x (fore-aft), M_x M_y = R_z(π)` — both body mirror planes preserve the task now that any direction is commandable |
| Height-scanner offset | `pos (0.6, 0.0, 20.0)` | `pos (0.0, 0.0, 20.0)` — required to lie on BOTH mirror planes (108 rays, obs 1149 unchanged) |
| RSI bank | forward-only frames | provenance-tagged bank merging BOTH heads of record (forward `source=0`, sideways `source=1`); re-yawed to a sampled facing, world velocity rotated, and the **first command staged** so the frame starts on-command with zero facing error |
| Terrain | corridor (gaps/hurdles/stones) | **ring**: clear central disc, then an annulus of randomly placed bars/slabs by difficulty; 8 sector goal anchors that never advance; both-axes edge mask (`parkour_field_to_mesh_xy`) |
| Parkour term / promotion | downrange distance vs. `cmd[:,0]·T` (dead for lateral/backward) | `OmniParkourEvent`: promotion by **tracking ratio** `ep_track_dist / ep_cmd_dist` (works for every direction); tile-centre spawn, radial/sector exposure |
| Preset variable | `KRABBY_PHASE` | `KRABBY_OMNI_PHASE` |
| Gym ids | `Isaac-Crab-Hex-{Flat-Walk,Teacher,Student}-v0` | `Isaac-Crab-Hex-Omni-{Walk,Teacher,Student}-v0` (+ `-Play-v0`; the student ids since the Task 4 pipeline, 2026-10-16) |
| RSL-RL experiment dirs | `crab_hex_{flat_walk,teacher,student}` | `crab_hex_omni_{flat_walk,teacher,student}` |
| Command telemetry | `error_vel_xy`, `error_vel_yaw`, `stand_frac_actual` | + `move`/`turn`/`move_turn_frac_actual`, `facing_err_abs`, `recap_frac`, and `yaw_progress` (the SIGNED mean `wz_b·sign(cmd_wz)` over the turning rows — the one number that separates "turns the wrong way" from "does not turn") |
| Eval harness | body-frame holds | same harness, **world-frame holds** (`speed, dir, face`) driven through the SAME `schedule_hook`/P-control training uses; `facing_metrics`, per-step travel-frame rotation |

Everything else — the forward 35 reward NAMES and their weights/ramps (the omni stack is those
35 plus `reward_yaw_progress`, armed in every window, and `reward_facing_turn`, weight 0.0 unless a
run arms it — **37 names**), the clock/stride/tripod reward
math, the contact proxy, DR knobs, PPO hyper-parameters, seed and env counts, the scan grid
size/resolution/ordering (108 rays) — is the forward recipe unchanged; `travel_frame.py` and the
pinned seam-site set are untouched (the omni cfg carries no `travel_yaw` — the stock 2-D
`track_lin_vel_xy_exp`, `penalty_tracking_error_l1`, `reward_forward_progress_along_command` and
`RewardStrideLength` are already correct for a 2-D body-frame command).

### The mirror sign tables, as measured (not as first drafted)

`crab_hex_omni_mirror.py`'s `HEAD_SIGNS_LR` (`M_y`, y→−y) is **numerically identical** to the
forward L/R table; `HEAD_SIGNS_FA` (`M_x`, fore-aft) differs from the sideways table at **slot 8
alone** (the body-frame command's x-component, which flips under `x→−x`). This is not an error —
the forward head's slots 5, 8 and 9 were structurally zero (`0*delta_yaw`, `0*cmd`) so their signs
were free and happened to already match what the omni head's live values need; only slot 8 carries
a genuinely different sign because it is now a real number under both tasks. `differ_from_forward_LR
== set()` and `differ_from_side_FA == {8}`, pinned by `tests/unit/test_crab_hex_omni_mirror.py`.

## The turning fix

**Finding that drove this design:** no head of record, forward or sideways, has ever turned. The
only turning evals on disk achieve `|wz| ≈ 0.003 rad/s` against 0.6–1.0 rad/s commanded; an earlier
"turning@10k" gate had passed on a vx proxy with the yaw-rate aggregate never recorded. The
plant's kinematic turn rate is ≈0.15–0.2 rad/s, so the stock `±1 rad/s` yaw command demanded 5× what
the plant can do and left `track_ang_vel_z_exp` (std √0.25) with no usable gradient there.

The fix, all landing together: a yaw-rate **cap** `ang_vel_max` 0.3 rad/s (`KRABBY_OMNI_ANG_VEL_MAX`,
replacing the stock ±1) with a tighter dead band `ang_vel_clip` 0.2 (a facing dead band of 0.133 rad
at stiffness 1.5, vs. the forward task's 0.267 rad); `track_ang_vel_z_exp` std tightened 0.5 → 0.15
(gradient across 0.15–0.3 rad/s — **reverted to 0.5 by Revision 4**, see below); the gait clock driven by turning (`r_turn` 1.2 m,
`KRABBY_OMNI_CLOCK_TURN_R`, so the smallest non-zero yaw command 0.2 gives clock speed 0.24, above
the 0.2 m/s stall floor); and `reward_facing_exp`, a facing reward with no tile mask and no command
gate, armed from stage **1c** (`KRABBY_YAW_W` 0.2 — inert at 0 in 1a/1b, which hold facing and have
no turning slots). Because the whole facing half rests on this fix and has never been validated
on this plant, the campaign runs a **500-iteration yaw-capability smoke** (turn-only slots, from
scratch) before any 5000-iteration window: it must show a median **signed yaw-progress rate**
`mean(wz · sign(cmd_wz)) ≥ 0.05 rad/s` (10× the record; the wobble-blind quantity — a plain `|wz|`
or `yaw_rate_ratio` reads ~0.28 rad/s of gait wobble on a head that does not rotate at all) and
median final heading error `≤ 0.6 rad` on the harness's 90° turn holds, or the mechanism is revised
(the first smoke failed and produced Revision 1 below) before training continues.

### Revision 1 — the yaw-progress reward (2026-09-17)

**The smoke failed.** `KRABBY_OMNI_PHASE=1c KRABBY_OMNI_SLOTS=0:0:1:0
KRABBY_FLAT_TERRAIN_FLAT_FRAC=1.0`, 500 iterations from scratch
(`parkour/logs/rsl_rl/crab_hex_omni_flat_walk/2026-09-16_20-35-23`): the policy learned to **stand**
(flat failure 0.50 → 0.12) and to **step in place** under the clock (tripod 0.47 on the turn holds),
but not to **rotate**. On the harness's `turn_l90` hold the yaw-rate command sat saturated at
**+0.30 rad/s for 8 s** while the median net body rotation was **−0.025 rad/s — the wrong sign** —
inside a mean `|wz|` of **0.28 rad/s of pure gait wobble**; training `facing_err_abs` never trended
down (0.27–0.43 throughout).

**Why the existing terms could not fix it.** Both facing terms are even functions of a signed
quantity read through wobble an order of magnitude larger than the drift they price:
`track_ang_vel_z_exp` (std 0.15 at the time; Revision 4 set it back to 0.5) and `reward_facing_exp` (weight 0.2) both pay about the same for
+0.28 and −0.28 rad/s, so one step of wobble swamps their gradient and neither can tell "rotating
towards the target" from "rotating away". And **nothing in the 35 rewarded rotating** the way
`reward_forward_progress_along_command` rewards translating — the task paid for *being* at the
right facing, never for *turning* towards it.

**The revision, chosen by the user: add the rotational twin.**
`reward_yaw_progress` = `clip(wz_b·sign(cmd_wz), ±ang_vel_max)`, gated on `cmd_wz ≠ 0`, weight 1.0
via `KRABBY_YAW_PROGRESS_W` in **every** window. 1a/1b draw no turning slot and hold their facing,
so no *commanded* turn exists to pay for there; the gate opens in those stages only when the
robot's own yaw drifts past the 0.133 rad dead band, and then the term pays for turning back — a
heading hold, aligned with what those stages already want. (It is not unconditionally zero in
1a/1b; `KRABBY_YAW_PROGRESS_W=0` would make it so, at the cost of splitting the dose.)
Three properties are load-bearing:

* **signed**, unlike the linear twin's `clamp(min=0)` — symmetric wobble nets exactly zero, so the
  gradient points at the *net* drift, which is the quantity that has to move;
* **clipped at the command's own `ang_vel_max`** (read off the command term's cfg at call time,
  `clip: None` in the params — so `KRABBY_OMNI_ANG_VEL_MAX` retunes cap and reward together): the
  reward saturates at the rate the policy is actually asked for and cannot be farmed by spinning
  faster than commanded, the rotational form of the wheelie exploit `max_speed_scale` 1.05 closed;
* **gated on `cmd_wz ≠ 0`**, which IS "|facing error| > the P-control's dead band" — no second
  threshold to tune, and no term pushing against the dead band the command just imposed.

`Metrics/base_velocity/yaw_progress` logs the same signed quantity during training (mean over the
rows commanding a turn), so the failure mode that cost this smoke 12 minutes of silence is now a
number on every print. The other two candidates (`ang_vel_max` 0.2, `r_turn` 2.0) are untouched and
still available if the re-smoke needs them.

### Revision 3 — the facing-error observation clip (2026-09-17)

**With Revision 2 live, the re-smoke turned — but the canary still failed.** A 1500-iteration
turn-only head (`crab_hex_omni_flat_walk/2026-09-16_21-38-25`) trained a real signed yaw-progress
rate, +0.086 rad/s and rising. Yet the harness's 90° canary (`turn_l90`/`turn_r90`) still FAILED —
all 16 episodes fell inside the ±π/2-face holds — while an in-band diagnostic at ±0.5 rad settled
every episode cleanly (16/16, progress 0.05–0.11 rad/s, no falls).

**The cause was the observation, not the command.** The yaw-rate P-control already saturates at
`ang_vel_max` beyond the 0.133 rad dead band, so an out-of-band facing target still drives the SAME
command the policy trained under. But the facing-error OBSERVATION (steering channels 6/7,
`wrap(heading_target − heading_w)`) carries the raw, unsaturated error: a head trained on
`|err| ≤ 0.6` rad (the 1c facing band) was handed **1.57 rad** on the 90° canary — 2.6× anything it
had ever seen — and that out-of-distribution input, not a command-saturation problem, is what
destabilised it. The plan's earlier claim that the gate is "band-independent because the
P-control saturates" was right for the COMMAND and wrong for the OBSERVATION.

**The fix: clip the observation at the band edge.** `facing_obs_clip` (knob
`KRABBY_OMNI_FACING_OBS_CLIP`, `None` by default = the raw error) symmetrically clamps steering
channels 6/7 to `±clip` before they reach the policy
(`crab_hex_omni_observations.py::CrabHexOmniParkourObservations._steering_channels`) — beyond the
dead band the P-control needs only the SIGN of the error, not its magnitude, so clipping loses no
information the command can act on. Re-run on the SAME 1500-iteration head with the clip at 0.6:
**PASS on the turning criterion** — signed yaw-progress rate **+0.063 / +0.094 / +0.071 rad/s** on
`turn_l90` / `turn_r90` / `move_turn`, completion 0.81 (3 falls vs. 16, down from 16/16 without the
clip). (`turn_l90`'s final heading error, 0.78 rad, still misses the WATCHED 0.6-rad line — `gate_facing`
is enforced from 2a, not on a 1c-formation head.)

**Adopted 2026-09-17 (user decision):** `KRABBY_OMNI_FACING_OBS_CLIP=0.6` in EVERY omni preset —
0.6 is the 1c facing band's own edge, and it stays there in 2a/2b/2c even though `KRABBY_OMNI_FACING`
itself widens to `0.2:1.2` then `0.2:2.4`: the band ramp only changes how LONG a turn lasts, not
what the policy must be able to see to resolve the dead-band edge, so the observation clip does not
widen with it.

### Revision 4 — the reward economy (2026-09-18)

**The 1c formation gate failed, and the diagnosis was not about turning.** Seed 3 ran
`1a → 1b → 1c` and `gate_1c` recorded completion 0.00 with 100/100 falls. Two separate things were
wrong, and only one of them was the policy
(`experiments/2026-09-16_1805_omni_formation/ANALYSIS_1c_failure_2026-09-18.md`, a 31-agent
workflow whose claims survived three-lens adversarial refutation):

1. **An eval defect (established, fixed in `d0fdd9c`).** The driver's canary env never carried
   `KRABBY_OMNI_FACING_OBS_CLIP`, so the policy was scored on a raw 1.57-rad facing error against a
   ±0.6-rad training support. The same head under the corrected driver completes **0.39**, with
   survival 1.00 on every translation hold. The recorded canary, and the light/ring rows, are void.
2. **A real policy failure the eval fix does not touch: the robot stopped travelling.** Speed
   tracking, measured in TRAINING, fell **0.747 (1a) → 0.433 (1b) → 0.245 (1c)** while mean reward
   *rose* 61 → 93. The 1c head survives every translation hold by stepping in place with a clean
   0.85-tripod rhythm at ~0.04 m/s against 0.25 commanded.

**Why stillness was the optimum.** Of the 1c head's 2.73/s positive income, clock + apex was 34 %,
the linear-velocity exponential 30 %, the angular-velocity exponential 28 %, facing 6.6 % — and the
terms that *require motion* totalled **1.2 %**. A Monte-Carlo of the 1c command sampler predicts
that a **zero-velocity** policy earns `track_lin_vel_xy_exp` 0.835 and L1 −0.182; the logged head
earned 0.826 / −0.177. It had found the standing solution to three digits.

**The fix — four values, uniform in every omni window** (user decision D, 2026-09-18; `OMNI_COMMON`
in `crab_hex_omni_phases.py`). Uniformity is deliberate: the chain lost forward travel at the
`1a → 1b` handoff, and a window whose economy differs from its neighbour's is exactly that handoff.

| knob | was | now | why |
|---|---|---|---|
| `KRABBY_TRACK_SIGMA2` | `0.1` (forward) | `0.04` | `exp(−‖cmd−v‖²/σ²)` pays a stander 0.835 at 0.1 and ~0.21 at 0.04 — standing stops being 99 % of walking's tracking income |
| `KRABBY_TRACK_L1_W` | `−1.0` (forward) | `−2.0` | the one term whose gradient does not vanish at `v = 0`; break-even for a stander at σ² 0.1 alone would need ≈ −2.9 |
| `KRABBY_OMNI_ANG_VEL_STD` | `0.15` (plan D4 class-body literal) | `0.5` (**the forward value**) | at 0.15 ordinary gait yaw wobble on the 88 % of steps that command NO turn costs 0.36/s at 0.10 rad/s and 0.63/s at 0.15 — a tax on walking larger than the whole translation income. The turning signal is carried by `reward_yaw_progress` (Revision 1), which did not exist when 0.15 was chosen |
| `KRABBY_OMNI_CLOCK_COMBINE` | `sum` (forward literal) | `product` | `reward_clock_schedule` stops paying `(swing half + stance half)` — a creeper collects the whole stance half free, ~0.5 ceiling — and pays `swing_quality × stance_quality`, which a foot that never leaves the ground multiplies toward 0 |

**The clock `combine` mechanism is the forward task's own, not new here.**
`crab_hex_clock_reward.clock_schedule_income(..., combine=...)` has taken `"sum"` / `"product"`
since 2026-08-22 (the basin-lottery fix), with its own unit tests; the forward rewards cfg declares
`params["combine"] = "sum"` and `KRABBY_CLOCK_COMBINE` applies it forward-side. Only the omni
*spelling* is new, so **no forward preset moves**. `KRABBY_OMNI_CLOCK_COMBINE` is applied by
`apply_omni_knobs` — after the forward `__post_init__` — so it wins if both are set. Note what
`"product"` does and does not do: it prices gait QUALITY (a foot that never swings earns nothing),
not travel. Making standing unprofitable is the tracking pair's job.

**Run shape (decision D).** A **from-scratch** 1c window of 5000–8000 iterations on the 1c preset
with these terms (`run_phases.py --phases 1c --from-scratch`), then 2a/2b resumed from its head.
Two safety nets land with it, both reading the TRAINING log rather than an eval:

* every gate (soft 1a/1b and `gate_1c`) additionally requires
  `Metrics/base_parkour/track_ratio_mean ≥ 0.6` averaged over the last 500 iterations — the seed-3
  numbers are 1a **0.693 PASS**, 1b **0.406 FAIL**, 1c **0.246 FAIL**, i.e. this floor alone would
  have halted the chain after 1b;
* a from-scratch window longer than 1000 iterations is aborted at iteration 1000 (`dead_walker`,
  `--continue`-overridable) if its its-800-1000 mean is below 0.5 — 1a formed a walker from scratch
  at 0.747 in exactly that budget.

**Status: the three tuned values are PROVISIONAL.** They are to be confirmed by an offline replay
on the saved 1a/1c raws (does the walker out-earn the creeper under these terms?) before the window
is launched. The plumbing is landed either way; the numbers may move.

#### Lever staged 2026-09-18: `KRABBY_OMNI_ANG_TURN_ONLY` (DEFAULT OFF)

The offline replay that was supposed to confirm the four values found that they do not clear the
campaign's `>= 25 %` walker-vs-creeper margin on their own (`fwd` hold, COMMAND margin **+16.6 %**;
`experiments/2026-09-16_1805_omni_formation/replay_reward_economy.md`), and it named the largest
remaining leak: `track_ang_vel_z_exp` is an *even* function of the yaw-rate **error**, so a
motionless robot with zero yaw error collects ~`0.98`/s of it — and with `std` back at the forward
`0.5`, on the ~88 % of 1c rows that command no turn, that free income is ~45 % of a stander's entire
positive income. Gating the term to rows with a **live** yaw command (`cmd[:, 2] != 0` — i.e. the
P-control outside its 0.133-rad dead band, the same gate `reward_yaw_progress` uses) takes the
stander's angular income to ~0 and moves the margin to **+37.5 %** (gate FAIL → PASS), with the
creeper's motion-requiring income share 2.5 % → 4.5 %. Restate it with
`replay_reward_economy.py --new-ang-turn-only`.

It ships **off**, as a lever rather than as a fifth Revision-4 value, because the gate also removes
the term's yaw-rate **damping** on non-turn rows: today a row with `cmd_wz == 0` pays the policy to
hold `wz_b` near zero — to walk straight and not wobble — and that pressure disappears entirely
under the gate, leaving `reward_facing_exp` (a position term, not a rate term) and the command's own
P-control to price heading there. That is a behavioural change, not a bookkeeping fix, so arming it
is a per-run decision:

```bash
KRABBY_OMNI_PHASE=1c KRABBY_PLANT=A15+B KRABBY_OMNI_ANG_TURN_ONLY=1 \
  python scripts/rsl_rl/train.py --task Isaac-Crab-Hex-Omni-Walk-v0 --headless ...
```

> **Arming it under `run_phases.py` takes an edit, not an export.** The driver's `_subenv`
> deletes **every** `KRABBY_*` key from the parent environment before launching a phase
> (`run_phases.py::_subenv` — the same scrubbing that hid the facing-clip defect), so
> `export KRABBY_OMNI_ANG_TURN_ONLY=1; ./launch_phases.sh ...` is silently dropped and the run
> trains the shipped economy while the launcher believes the lever is on. Under the driver the
> knob has to reach the window's `env` dict. Verify either way from the run's own
> `params/env.yaml`: `rewards.track_ang_vel_z_exp.func` must read
> `...crab_hex_omni_rewards:track_ang_vel_z_exp_turn_gated`, not
> `isaaclab.envs.mdp.rewards:track_ang_vel_z_exp`.

Landed: `mdp/crab_hex_omni_rewards.py::track_ang_vel_z_exp_turn_gated` (a drop-in twin with the
stock argument order that **calls** the stock function and multiplies by the mask — it never
re-derives the kernel, and `std` passes straight through, so `KRABBY_OMNI_ANG_VEL_STD` still owns
the width), the knob in `config/crab_hex/omni_knobs.py::_apply_ang_turn_only_knob` (applied right
after the `std` knob, refusing loudly if the term is missing, has lost `std`, or already carries a
func this knob does not know), and unit/delta coverage of both the armed and the shipped state.
The rewards **class body** keeps the stock func and **no preset sets the variable** — the
knob-timing pillar: a cfg class body carries its declared value and knobs move it.

## The three rules

1. **Never export `KRABBY_PHASE` or `KRABBY_SIDE_PHASE` in an omni process.**
   `crab_hex_omni_phases.py::activate_phase` raises `RuntimeError` if `KRABBY_OMNI_PHASE` is set
   together with EITHER other preset variable — one task per process, because the expanded
   `KRABBY_*` knob names are shared across all three packages and whichever activation ran first
   would have `setdefault`-ed them already.
2. **`KRABBY_FLAT_TERRAIN_GEOM` must be `ring`, `field` or `site` in EVERY omni process, preset or not.**
   `apply_omni_ring_knobs` (called unconditionally in `__post_init__` — train, play, or eval) dispatches
   through `require_omni_geom`, which raises if the value is anything else, including unset, and also
   raises when `KRABBY_RING_*` and `KRABBY_FIELD_*` knobs are mixed (`field` = the phase-2 wall field
   the `f19_6`..`f19_8` heads trained on; omni phase-2 plan, 2026-10-06; `site` = the rough-terrain course c1 and C1S
   trained on, rough-terrain campaign 2026-11-10: it refuses `KRABBY_RING_*` and allows `KRABBY_FIELD_*`, which
   configure its two legacy-field columns): a leaked forward/
   sideways corridor preset would otherwise train happily on corridors while every omni reward,
   the ring spawn and the radial exposure ledger quietly measured a course that is not there. The
   omni presets set it in every window; a manual run (e.g. viewing a checkpoint) must set it too.
3. **`KRABBY_HEADING` is refused, not ignored.** `_check_omni` raises if it is set: the
   forward/sideways heading-P-control mechanism is inert under the omni command term (the facing
   sampler and `reward_facing_exp` replace it outright), and a run launched with it set would look
   configured for turning while being nothing of the sort.

## Presets (`KRABBY_OMNI_PHASE`, `crab_hex_omni_phases.py`)

Phase 1 is **three stages**, all built from the forward window-0 env (`FORMATION` +
`WALKING_SLOTS` + `LONG_EPISODES`), differing only in the command sampler's direction band, slot
mix and RSI frame source:

| stage | iterations | resume | task | `KRABBY_OMNI_DIR_BAND` | `KRABBY_OMNI_SLOTS` (stand:move:turn:move_turn) | RSI `source` | facing band |
|---|---|---|---|---|---|---|---|
| `1a` | 1000 | scratch | Omni-Walk | `0:0` (body +x) | `0.2:0.8:0:0` | `0` (forward) | held (no turning slots) |
| `1b` | 1000 | `1a` | Omni-Walk | `1.5708:1.5708` (body +y) | `0.2:0.8:0:0` | `1` (sideways) | held |
| `1c` | 5000 | `1b` | Omni-Walk | unset (world-uniform) | `0.15:0.55:0.10:0.20` | `all` | `0.2:0.6` |
| `2a` | 5000 | `1c` | Omni-Teacher | unset | `0.15:0.45:0.15:0.25` | `all` | `0.2:1.2` |
| `2b` | 5000 | `2a` | Omni-Teacher | unset | same as 2a | `all` | `0.2:2.4` |
| `2c` | 5000 | `2b` | Omni-Teacher | unset | same as 2a | `all` | `0.2:2.4` (clock anneal 1.0→0.5) |
| `2c_clockheld` | 5000 | `2b` (**not** `2c`) | Omni-Teacher | unset | same as 2a | `all` | `0.2:2.4` (`KRABBY_CLOCK_W=1.0`, no phase-out — the anneal-vs-iterations control) |

**Body-frame twins `1a_b` / `1b_b` / `2a_b`** (2026-10-15, robot-frame `(vx, vy, wz)` command campaign
`experiments/2026-10-15_body_cmd`, STOPPED): the base preset's env plus `BODY_DELTA`
(`KRABBY_OMNI_COMMAND_FRAME=body`, `KRABBY_OMNI_FACING_OBS_ENCODING=none`, `KRABBY_YAW_PROGRESS_W=2.0`,
`KRABBY_YAW_W=0.2`, `KRABBY_RSI_FRAC=0`; drops `KRABBY_OMNI_FACING` / `KRABBY_OMNI_FACING_OBS_CLIP`). They are in
`PHASES` but not in `PHASE_NAMES`, and refuse to build until the campaign overlay supplies the measured body
envelope (`KRABBY_OMNI_BODY_ENVELOPE` / `KRABBY_OMNI_BODY_CAP`).

Per-window deltas re-pointed on every stage: `KRABBY_RSI_BANK` → the omni bank,
`KRABBY_FLAT_TERRAIN_GEOM=ring`, `KRABBY_TERRAIN_PROMOTE=0.45:0.25` (ratio semantics, not the
forward horizon scaling); `KRABBY_OMNI_SPEED_ELLIPSE=0.35:0.25:0.25`, `KRABBY_OMNI_ANG_VEL_MAX=0.3`,
`KRABBY_OMNI_CLOCK_TURN_R=1.2`, `KRABBY_OMNI_YAW_RANGE=-3.14159:3.14159`,
`KRABBY_YAW_PROGRESS_W=1.0` (the added rotational-progress term — armed everywhere; 1a/1b command
no turn, so the only thing it pays there is correcting yaw drift back to the held facing),
`KRABBY_OMNI_FACING_OBS_CLIP=0.6` (Revision 3, 2026-09-17 — the facing-error observation clip,
fixed at the 1c facing band's edge in every window regardless of that window's own facing-band
ramp), and the Revision 4 reward economy (2026-09-18): `KRABBY_TRACK_SIGMA2=0.04`,
`KRABBY_TRACK_L1_W=-2.0`, `KRABBY_OMNI_ANG_VEL_STD=0.5`, `KRABBY_OMNI_CLOCK_COMBINE=product` —
in every window; dropped
everywhere: `KRABBY_HEADING`, `KRABBY_RSI_SPAWN_FIX`, the corridor knobs (`KRABBY_CORRIDOR_HALF_WIDTH`
etc. — defensive, they never appear in a forward window today). Everything else — gait weights,
`KRABBY_PHASEOUT` ramps, `EPISODE_S 40`, `RESAMPLE_S 10:10`, `RSI_FRAC
0.2`, DR, `EDGE_W`/`STUMBLE_W`/`COLLISION_W`/`CLEARANCE_W`/`FOOT_CLEAR_*`/`SWING_MIN_CLEAR_W`,
`GOAL_VEL_W`, `FLAT_TERRAIN_MODE/FLAT_FRAC/DIFF` — is the forward window's own values, carried
unchanged. (`TRACK_SIGMA2`/`TRACK_L1_W` used to be on that carried-unchanged list; Revision 4 moved
them.) No student preset: the depth student is distilled from the teacher head (c1 for C1S, TDR for c31000, T* for
F19's c28000) on preset `2a` by `experiments/tools/pipeline/distill.sh` (see the Task 4 section below).

### Omni-only knobs (`config/crab_hex/omni_knobs.py`, `mdp/omni_terrain_knobs.py`)

`KRABBY_OMNI_SLOTS` (`stand:move:turn:move_turn`, non-negative, not all zero) ·
`KRABBY_OMNI_DIR_BAND` (`lo:hi` body-relative radians, or empty/`none`/`off` for world-uniform) ·
`KRABBY_OMNI_SPEED_ELLIPSE` (`a:b:c` m/s, fore-aft/lateral/backward, must clear the walk floor) ·
`KRABBY_OMNI_FACING` (`lo:hi` radians, `0 <= lo <= hi`) · `KRABBY_OMNI_ANG_VEL_MAX` (rad/s, must
exceed `ang_vel_clip`; `KRABBY_OMNI_ANG_VEL_CLIP` moves the dead band, below) ·
`KRABBY_OMNI_CLOCK_TURN_R` (metres, **`> 0`** — `apply_omni_knobs` runs a cross-knob CLOCK RULE
after the command knobs and refuses `omni_clock_turn_radius × ang_vel_max < 0.25 m/s`
(`CLOCK_TURN_MIN_SPEED`), naming both variables and both values. That inequality also refuses
`CLOCK_TURN_R=0` — the forward "turning does not drive the clock" behaviour — deliberately: below
0.25 m/s the gait clock STOPS, so a turn stage would train a statue while both knobs looked
individually reasonable, and a 0 is indistinguishable from a mis-set radius. Inert on every preset
and on the class-body defaults: 1.2 × 0.3 = 0.36) · `KRABBY_OMNI_YAW_RANGE`
(`lo:hi` spawn-yaw band radians, applied to BOTH the ring spawn and the RSI re-yaw) ·
`KRABBY_OMNI_RSI_SOURCE` (`0`, `1`, or `all`) · `KRABBY_RING_CLEAR_R` (metres) · `KRABBY_RING_BLOCKS`
(`sparse:dense` counts) · `KRABBY_YAW_PROGRESS_W` (the added `reward_yaw_progress` term's weight;
presence-based like the forward `_W` knobs, so `=0` is a legitimate ablation. Named without the
`OMNI` infix because it is a reward dose, but it is applied by `apply_omni_knobs` rather than by the
forward `_overrides` table — no forward cfg has that term) · `KRABBY_OMNI_FACING_OBS_CLIP` (rad,
must be `> 0`; writes `params["facing_obs_clip"]` onto every omni observation term, raises if none
is installed; symmetrically clips steering channels 6/7 — see Revision 3 above; armed at `0.6` in
every preset) · `KRABBY_OMNI_ANG_VEL_STD` (rad/s, must be `> 0`; writes
`rewards.track_ang_vel_z_exp.params["std"]`, raises if the term is missing — Revision 4, armed at
`0.5` in every preset) · `KRABBY_OMNI_CLOCK_COMBINE` (`sum` | `product`; writes `params["combine"]`
onto every reward term that already HAS that key — today `reward_clock_schedule` only, since
`clock_swing_apex_income` takes no such argument — raises if no term does. Applied after the
forward block, so it wins over the forward-owned `KRABBY_CLOCK_COMBINE`; Revision 4, armed at
`product` in every preset) · `KRABBY_OMNI_ANG_TURN_ONLY` (`0` | `1`, nothing else parses; `1`
swaps `rewards.track_ang_vel_z_exp`'s **func** — not a param — for
`crab_hex_omni_rewards.track_ang_vel_z_exp_turn_gated`, keeping the weight and every param.
**Staged 2026-09-18, DEFAULT OFF — set by no preset**; see the note below). `KRABBY_RSI_BANK` /
`KRABBY_RSI_FRAC` are shared with the forward task, as are `KRABBY_TRACK_SIGMA2` /
`KRABBY_TRACK_L1_W` (the omni presets re-point both: Revision 4). **Six more omni knobs landed
2026-09-19 for the candidate ladder** (`KRABBY_OMNI_CMD_POOL`, `_ANG_VEL_CLIP`, `_FACING_TURN_W`,
`_TRACK_FACING_SIGMA`, `_PROGRESS_W`, `_FACING_OBS_ENCODING`) — all default-off and set by no
preset; they have their own two subsections below.

### The facing/tracking ladder levers (2026-09-19) — six knobs, ALL default-off, set by NO preset

Landed for the candidate ladder
(`experiments/2026-09-19_facing_tracking_ladder/CHARTER.md`, plan
`the-facing-and-tracking-fancy-breeze.md`). Unset or blank, every one of them is a **bitwise
no-op** — that is what keeps the shipped `1a`…`2c` windows reproducible while the campaign drives
them as env overlays. They are applied by `apply_omni_knobs` (`config/crab_hex/omni_knobs.py`);
every parser is pure and Isaac-free.

| variable | writes | domain / guard |
|---|---|---|
| `KRABBY_OMNI_CMD_POOL` | `commands.base_velocity.cmd_pool` — the pool STRING, stored verbatim so a config dump says exactly what the launcher asked for | the grammar below; blank ⇒ `None` (like `DIR_BAND`). Refused together with `dir_band`, and the parsed pool's slot projection must equal `KRABBY_OMNI_SLOTS` within `POOL_SLOT_MATCH_TOL` 1e-6 |
| `KRABBY_OMNI_ANG_VEL_CLIP` | `commands.base_velocity.clips.ang_vel_clip` — the facing P-control's dead band | a single float `> 0`, and `ang_vel_max` must still exceed it. Class-body value 0.2 (dead band 0.133 rad at stiffness 1.5) |
| `KRABBY_OMNI_FACING_TURN_W` | `rewards.reward_facing_turn.weight` (the 37th name, below) | float `>= 0`; presence-based, so `=0` is a legitimate ablation. Raises by name if the term is missing |
| `KRABBY_OMNI_TRACK_FACING_SIGMA` | swaps `rewards.track_lin_vel_xy_exp`'s **func** for `crab_hex_omni_rewards.track_lin_vel_xy_exp_facing_coupled` and writes `params["facing_sigma"]` | float `> 0`. The `ANG_TURN_ONLY` swap pattern with the same three guards: it refuses if the term is missing, has lost `std`, or already carries a func this knob does not know. Unset = the stock kernel, bitwise |
| `KRABBY_OMNI_PROGRESS_W` | `rewards.reward_forward_progress_along_command.weight` | float `>= 0` |
| `KRABBY_OMNI_FACING_OBS_ENCODING` | the omni observation term's `params["facing_obs_encoding"]`, via `_omni_obs_terms(cfg)` | `raw` (default, bitwise) or `sincos`, nothing else parses |

**`reward_facing_turn` — the 37th reward name, weight 0.0 in the class body.**
`reward_facing_exp_turn_slot` = `reward_facing_exp × (slot_id >= SLOT_TURN)`, i.e. the settle bonus
paid ONLY on the turn and move+turn slots and exactly **0** on every translation row. The gate is
the drawn SLOT, deliberately **not** `cmd_wz != 0`: the P-control's dead-band gate closes exactly
when a turn succeeds, so gating on it would reward overshoot. The term carries `parkour_name`
(accepted and ignored) so its `params/env.yaml` block is identical to `reward_tracking_yaw`'s — the
pair reads as one facing term with and without the gate. The omni reward stack is therefore **37
names**: the forward 35, plus `reward_yaw_progress` (armed everywhere) and `reward_facing_turn`
(off unless a run sets `KRABBY_OMNI_FACING_TURN_W`).

**`sincos` facing encoding, and the mirror signs it moves.** Under `raw`, steering slots 6 and 7
both carry `wrap(heading_target − heading_w)` clipped to `±facing_obs_clip`; under `sincos` they
carry `sin(err)` and `cos(err)` of the **UNCLIPPED** error, which is bounded by construction and
keeps the magnitude information the 0.6-rad clip destroys above the band edge. The clip is therefore
**ignored, not applied and not refused**, under `sincos`: clipping first would cap slot 7 at
`cos(0.6) = 0.825` and make the whole lever silently inert on top of every preset (all of which set
the clip at 0.6). `crab_hex_omni_mirror.head_signs(encoding)` returns the tables:
`sin` is ODD, so slot 6 keeps **−1** in both `HEAD_SIGNS_LR` and `HEAD_SIGNS_FA`; `cos` is EVEN, so
slot 7 becomes **+1 in both** — the one entry that differs between the encodings. The composed
`R_z(π)` table is the elementwise product and is **+1 at both facing slots under either encoding**,
which is the derivation's own consistency check. The module constants stay the `raw` literals
byte-for-byte and `build_mirrors` resolves the encoding from
`env.cfg.observations.policy.extreme_parkour_observations.params["facing_obs_encoding"]`, raising a
named `ValueError` when that path cannot be walked — **never a silent `raw`**, because the wrong
sign table is a plausible-looking training corruption. That declaration in
`crab_hex_omni_env_cfg.py` is load-bearing for every EVAL row too (see `EVAL_CARRY_DEFAULTS` below).

### The command pool (`KRABBY_OMNI_CMD_POOL`)

The capability curriculum's sampler. Today the command term draws a REGIME SLOT from
`KRABBY_OMNI_SLOTS` (`stand:move:turn:move_turn`) and then a direction from one band; a pool names
the individual COMMAND TYPES instead and **projects onto the same 2-bit slot**, so every downstream
reward, metric, gate and eval is unchanged. With no pool the legacy path runs **bitwise unchanged**
(same five uniforms per row, in the same order).

```
KRABBY_OMNI_CMD_POOL="name:weight[:ang_scale[:speed_scale]],..."
# e.g. the c2 stage:  stand:0.2,fwd:0.3,side_l:0.2,side_r:0.2,back:0.1
# with a per-type yaw-cap scale:  ...,turn:0.15:0.3,fwd_turn:0.05:0.3
```

The twelve types (`crab_hex_omni_command_math.POOL_TYPES`, in this order — the order a bitwise
legacy twin must be written in):

| type | slot | frame | body band |
|---|---|---|---|
| `stand` | 0 stand | body | (0, 0) |
| `fwd` · `side_l` · `side_r` · `back` | 1 move | body | (0,0) · (+π/2,+π/2) · (−π/2,−π/2) · (π,π) |
| `omni` | 1 move | **WORLD** | the full `travel_dir_range` |
| `turn` | 2 turn | body | (0, 0) |
| `fwd_turn` · `side_l_turn` · `side_r_turn` · `back_turn` | 3 move+turn | body | as their travel twins |
| `omni_turn` | 3 move+turn | **WORLD** | the full range |

`side_l` / `side_r` are SEPARATE types (the shipped `dir_band` can express only one lateral
direction at a time, and the RSI bank's source-1 frames are left-leading only), and `back` is its
own type rather than a widening of `omni` so a stage can enable backward travel without enabling
every bearing at once.

- **Grammar.** Weight `>= 0` (an explicit `0.0` is legal and KEPT, so the type list, the metric
  names and the render round trip stay stable; not all weights may be zero). `ang_scale` and
  `speed_scale` default to 1.0 and must be strictly positive. Unknown names, duplicates, negative or
  non-finite weights, empty tokens and tokens with more than four fields are all refused BY NAME —
  every one of those failures is silent in a training log. Whitespace is tolerated.
  `render_cmd_pool` emits the shortest faithful form (2/3/4 fields) in the pool's own order with
  `repr(float)` precision, so render → parse round-trips.
- **Projection rule.** `_validate_omni_cfg` REQUIRES the parsed pool's normalised slot projection to
  equal the normalised `slot_probs` (`KRABBY_OMNI_SLOTS`) within `POOL_SLOT_MATCH_TOL` **1e-6**, and
  refuses a pool together with a `dir_band`. The ladder's recipe validator applies the same
  comparison at LOAD time, so a stale `SLOTS` beside an edited pool dies before a GPU window is
  booked. `CmdPool.projected_slot_probs()` computes it and `CmdPool.rescale_to(slot_probs)` goes the
  other way (used to build the 2a/2b teacher pool from the final stage's, round-trip pinned).
- **`ang_scale` / `speed_scale`.** `ang_scale` scales that type's rows' P-control cap AND clip;
  `speed_scale` scales the ellipse cap at draw time. A **construction-time refusal** keeps every
  scaled draw above the gait clock's stop threshold (`CLOCK_CMD_STOP_M_S` 0.2 m/s): a legal
  `speed_scale` must exceed `pool_speed_scale_floor(name, speed_ellipse, walk_floor +
  MIN_CAP_HEADROOM_M_S)`, which at the shipped ellipse (0.35, 0.25, 0.25) with `lin_vel_clip` 0.2 is
  **0.88** for `omni`/`omni_turn`/`side_*`/`back`(+`_turn`) and **0.6286** for `fwd`/`fwd_turn`
  (`scale == 1.0` is always legal). The tightness is a property of the ellipse — smallest semi-axis
  0.25 against a 0.21 floor leaves 0.04 m/s of room — not of the guard: scaling the whole band
  instead would put EVERY draw of a scaled type below 0.2 m/s, where the clock freezes, converting a
  loud refusal into exactly the silent creeper the floor exists to catch. To buy room, widen
  `KRABBY_OMNI_SPEED_ELLIPSE` or lower `lin_vel_clip` in the same overlay. The refusal message names
  the largest legal scale and both remedies.
- **`POOL_FLOOR_SHARE = 0.025`** — the smallest share a curriculum stage may give a type it has
  ENABLED. Below it a type is in the config dump and absent from the training distribution (at 64
  envs and 10-s resampling a 1 % type is drawn a few times a minute). The ladder's validator imports
  the constant rather than re-spelling it.
- **The `−1` sentinel.** `pool_tables` builds `K+1`-entry tables whose TRAILING entry is the unit
  scale, and `type_id = −1` indexes it by ordinary negative indexing — so an eval `schedule_hook`
  row, an RSI-staged row, and every row of a pool-less run resolve to **exactly the global cap**.
  (Pinned in both directions, including against the `clamp_min(0)` slip that would silently hand
  those rows the FIRST type's scale.)
- **Metrics — only with a pool.** Two families appear beside the nine shipped names:
  `Metrics/base_velocity/pool_<name>_frac`, the **step-weighted** share of steps spent in that type
  (the `*_frac_actual` slot metrics' per-type twin, staged rows in no type), and
  `Metrics/base_velocity/pool_<name>_draws`, a **LIFETIME running fraction of draws** — overwritten
  every step and NEVER reset, so it is what Verification 3(b) needs on a fresh run (`_draws` ≈ the
  weights) but is not comparable across a resumed run and drifts towards the whole-run mix. A
  pool-less run logs exactly the nine legacy names, which is what keeps the nine-name metric test
  green. `run_phases.exposure_from_log` collects both families by the prefix
  `Metrics/base_velocity/pool_`.
- **Slot-gated tracking telemetry (WATCH).** `Metrics/base_parkour/track_ratio_move_mean` is
  `ep_track_dist_move / ep_cmd_dist_move` accumulated over `SLOT_MOVE` steps ONLY (moving, not
  turning), with the same `min_cmd_dist_m` validity rule as `track_ratio_mean`. It exists because the
  un-gated `track_ratio_mean` includes the ≈20 % move+turn rows, where the commanded turn is
  infeasible on this plant — so a successful facing fix LOWERS the un-gated ratio by design. It is
  emitted on the legacy path too (printed as 0 until the first finished walking episode, exactly like
  `track_ratio_mean`), and `OMNI_EXTRA_KEYS` is now five names:
  `track_ratio_mean, track_ratio_move_mean, heading_err_rms_mean, block_steps_mean, r_max_mean`.

## Training

From `parkour/` (`$PY` = `/home/nickmagus/krabby/isaac_venv/bin/python`):

```bash
# stage 1a: from scratch, body +x only
KRABBY_OMNI_PHASE=1a $PY scripts/rsl_rl/train.py \
  --task Isaac-Crab-Hex-Omni-Walk-v0 --headless --num_envs 256 --seed 3 --max_iterations 1000

# stage 1b: resume 1a, body +y only
KRABBY_OMNI_PHASE=1b $PY scripts/rsl_rl/train.py \
  --task Isaac-Crab-Hex-Omni-Walk-v0 --headless --num_envs 256 --seed 3 --max_iterations 1000 \
  --resume --checkpoint <abs path to the 1a head>

# stage 1c: resume 1b, any world direction + facing
KRABBY_OMNI_PHASE=1c $PY scripts/rsl_rl/train.py \
  --task Isaac-Crab-Hex-Omni-Walk-v0 --headless --num_envs 256 --seed 3 --max_iterations 5000 \
  --resume --checkpoint <abs path to the 1b head>

# phases 2a/2b/2c/2c_clockheld: teacher, resumed from the previous phase's head
# (2c and 2c_clockheld BOTH resume the 2b head -- never chain one from the other)
KRABBY_OMNI_PHASE=2a $PY scripts/rsl_rl/train.py \
  --task Isaac-Crab-Hex-Omni-Teacher-v0 --headless --num_envs 256 --seed 3 --max_iterations 5000 \
  --resume --checkpoint <abs path to the 1c head>
```

Never set `KRABBY_PHASE` or `KRABBY_SIDE_PHASE` in the same process — see "The three rules" above.

**Registration.** Same mechanism as the sideways task: the package is discovered by
`parkour_tasks/__init__.py::import_packages`, which only runs when the `parkour_tasks` source dir
is on `sys.path` ahead of `parkour/` — `train.py`, `play.py` and the eval harness already put it
first. Import order is forward → omni → sideways.

### Driver (unattended, multi-phase)

```bash
OMNI=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task
"$OMNI/experiments/tools/launch_phases.sh" --campaign-dir <campaign dir> --plant A15+B \
  --phases 1a,1b,1c,2a,2b --seed 3
"$OMNI/experiments/tools/heartbeat_phases.sh" <unit> <campaign dir> 1800
# from EACH seed's 2b head, two SEPARATE launches (never listed together):
"$OMNI/experiments/tools/launch_phases.sh" --campaign-dir <campaign dir> --plant A15+B \
  --phases 2c --seed 3 --from-checkpoint <2b head>
"$OMNI/experiments/tools/launch_phases.sh" --campaign-dir <campaign dir> --plant A15+B \
  --phases 2c_clockheld --seed 3 --from-checkpoint <2b head>
```

The driver's default `--phases` is `1a,1b,1c,2a,2b` and default `--pause-after` is `2b` (the
decision point). This driver trains no student: its training subprocess env carries only
`KRABBY_OMNI_PHASE` / `KRABBY_PLANT`. The omni depth student (`Isaac-Crab-Hex-Omni-Student-v0`) is
trained by the Task 4 pipeline's distill stage (`experiments/tools/pipeline/distill.sh`; the head of record is
`policy/h19_11_student/`). Halts (each notifies; `--continue` overrides, `--redo`
reruns): `dead_plant` (soundness at 2000 iterations on FROM-SCRATCH windows only, the sideways rule —
no omni window qualifies (1a is 1000 it), so collapse is covered by the soft gates and `gate_1c`), `gate_1a`/`gate_1b` (soft, short-stage), `gate_1c` (the written
formation gate), `gate_facing` (the turn-rate gate from 2a; facing precision watched), `nan`, `infra`.

Since 2026-09-19 `run_phases.py` also refuses a `state.json` that carries a `ladder` key (`SystemExit`
naming `run_candidates.py`, raised before any write, so no `logs/` is created): a ladder campaign
directory belongs to the candidate driver below, never to the phase chain.

### The candidate ladder (autonomous, ranked candidates)

A second driver, `experiments/tools/run_candidates.py`, works down a RANKED list of candidate
recipes: each is screened once (seed 3, 8000 iterations of the effective recipe's chain), decided by
a pure function of the eval summary and a MEASURED resolution, and — when the outcome is inside that
resolution — adopted or rejected SPECULATIVELY so the campaign keeps moving while the confirming
seed-2 pair runs as the next windows. The user is notified of every decision and may confirm
(freeze) or overrule any of them; an overrule discards the work done under the wrong branch (SQUASH)
and the queue resumes from the new choice. It reuses `run_phases.py`'s subprocess layer by
import-by-path (`train_retry`, `eval_morph`/`eval_obst`, `summarize`, `Campaign`,
`_wait_isaac_clear`, `CURRENT_CHILD`) and edits nothing in it.

**Files.** Tools in `experiments/tools/`: `run_candidates.py` (the driver), `resolution.py` (the
paired-bootstrap resolution, step 0), `ledger_cli.py` (the read/override CLI **and** the notification
contract), `launch_candidates.sh` (the launcher; `launch_candidates.sh --campaign-dir <dir> --reference-chain
NAME [--seed N]` runs one `references:` chain instead of the ladder — the form the Task 4 pipeline queues per
stage; see `run_candidates.py --help`). Campaign directory (`experiments/<date>_<name>/`):
`candidates.yaml` (chains, ranked candidates, milestones, the decision rule, the resolution inputs —
the driver contains no dated path and no candidate), `resolution.json`, `ledger.json`
(driver-owned, atomic), `ledger_overrides.jsonl` (CLI-owned, append-only, one uuid per line),
`state.json`/`heads.json` (the same contract `heartbeat_phases.sh` reads), `REPORT.md`,
`CHANGELOG.md`, `notify.log`, `orchestrator.log`, and a `STOP` control file.

**Launch, watch, dry-run:**

```bash
R=/home/nickmagus/krabby/krabby-research
PY=/home/nickmagus/krabby/isaac_venv/bin/python
OMNI=$R/parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task
LAD=$OMNI/experiments/2026-09-19_facing_tracking_ladder
"$OMNI/experiments/tools/launch_candidates.sh" --campaign-dir "$LAD"     # prints the unit name
"$OMNI/experiments/tools/heartbeat_phases.sh" <unit> "$LAD" 1800         # unchanged
# print the derived queue, every stage env, the validator verdicts, D00 and code_sha; no GPU,
# no state.json, no ledger:
$PY "$OMNI/experiments/tools/run_candidates.py" --campaign-dir /tmp/ladder_dry \
  --candidates "$LAD/candidates.yaml" --dry-run
```

The launcher is `systemd-run --user --unit cands-<dir>-<epoch>` with `OOMPolicy=continue`,
`MemoryMax=48G`, `MemorySwapMax=0`, `KillMode=mixed`, `TimeoutStopSec=360` and **no `timeout`
wrapper** (a many-day campaign; `--max-wall-h` parks cleanly at `await_user:relaunch` instead). It
refuses to start beside another `run_phases.py`/`run_candidates.py` and waits up to 10 min for any
other Isaac process. `systemctl --user stop <unit>` is the EMERGENCY path: `KillMode=mixed` SIGTERMs
the driver only, so its own handler stops the Kit child with SIGTERM first — a SIGKILL of a live Kit
corrupts its `DerivedDataCache`. The normal stop is `ledger_cli.py ... stop`.

**The notify/ledger protocol.** The driver appends one physical line per event to `notify.log`
(`%Y-%m-%d %H:%M TAG <id> | field | ...`, absolute paths), produced by `ledger_cli.format_notify`
and parsed back by `ledger_cli.parse_notify`. Fifteen tags: `RESOLUTION, DECISION, CONFIRM,
SELF-OVERRULE, OVERRIDE-APPLIED, SQUASH, MILESTONE, RETENTION, INFRA, HALT, DONE, RELAUNCH, AWAIT,
MIGRATION, REFERENCE` (`MIGRATION`, per-category plan 2026-09-21, carries the eval-only rescreen/reeval/rescore
items that move a paused campaign onto a new `eval_sha` — its lines say "eval-only": nothing
trains; `REFERENCE`, clock-deprecation plan 2026-09-23, is a finished `--reference-chain` run, judged by
hand, no decision).
Every DECISION line carries both blocks with their `z` and `R`, the four guards, the anchored-drift
verdict, the resolution id and levels, a WATCH row, the next queued item, and the exact commands to
answer it. The user answers through the CLI, which writes ONLY `ledger_overrides.jsonl` — never
`ledger.json`, never `state.json` — so an answer is a durable uuid-stamped fact that a RUNNING driver
picks up at its next `ingest_overrides()` (within one poll tick) and a STOPPED driver picks up at its
next launch:

```bash
# $R / $PY / $OMNI / $LAD as assigned in the launch block above (same shell), or copy the
# assignment block from the ladder CHARTER's "How to confirm, overrule, decide, resume".
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" pending
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" show [<id>] [--json]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" confirm <Did> [--why "..."] [--cancel-pair]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" overrule <Did> --choose ADOPT|REJECT|SKIP|PASS|WATCH|FAIL --why "..." [--cancel-pair]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" decide <Cid> --choose run|skip [--why "..."]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" resume-milestone <Mid> (--accept | --drop <Cid>) [--why "..."]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" ack-flag <Did> [--why "..."]
$PY "$OMNI/experiments/tools/ledger_cli.py" --campaign-dir "$LAD" stop | unstop
```

`overrule` of a `resolution`, `measurement` or `baseline` entry is refused (those are measurements,
not choices), and the CLI prints "driver not running — applied at next launch" when the recorded unit
is inactive.

**`code_sha`.** Every experiment header records a sha256 over the blob ids of `git ls-tree -r HEAD`
under the omni `mdp`/`config`, the forward `config`/`mdp`/`scripts/gait_eval`, `parkour/scripts`,
`parkour/parkour_isaaclab`, `experiments/tools/run_phases.py` and
`experiments/eval/scenarios_omni.yaml`, after an `fnmatch` filter drops `*.md`,
`*/experiments/20*`, `*/tests/*` and `tests/*`. A launch is REFUSED while any of those paths is
dirty or untracked, and a CHANGED hash at relaunch is refused without `--accept-code-change <why>`.
Record and docs commits (a campaign directory, this README, `docs/FOLDER_LAYOUT.md`) leave it
unchanged — which is what lets a campaign commit its own records while it runs. The three ladder
tools are OUTSIDE the hash by design and are recorded informationally per entry as `tools_sha`.

**`eval_sha` vs `code_sha` (per-category plan 2026-09-21, D8).** The eval-side files
(`scripts/gait_eval/`, `eval_crab_hex_gait.py`, `experiments/eval/scenarios_omni.yaml`,
`experiments/tools/run_phases.py` and `eval_categories.py`; since 2026-10-15 also
`experiments/eval/scenarios_omni_body.yaml`) were split out of `code_sha`'s pathspec
into their own `EVAL_PATHSPECS`/`eval_sha()`, so an eval-only change (a new metric, a new manifest
row) no longer forces a training rerun. Every header/entry now carries `eval_sha`, and `ok_screen`
additionally requires it to equal the current one, so a screen measured under an old eval is never a
control or an anchor until it is rescreened. A changed `eval_sha` is refused without
`--accept-eval-change WHY`; a campaign with a recorded `code_sha` and no `eval_sha` (every
pre-suite campaign) counts as changed too, and `main()` tries an ALIAS PROOF first —
`code_sha_at(commit, pathspecs)` finds the newest commit whose training-side tree under the
pre-split pathspecs equals the recorded `code_sha`, then checks that the SAME commit's tree under
the narrowed, current `CODE_PATHSPECS` equals today's `code_sha()`. A successful proof appends
`{sha, proved_at, why, at}` to `lad.code_sha_aliases` (which `ok_runs`/`baseline_label` read as
equivalent to the current `code_sha`) and the launch proceeds without a `B<k>` rerun; a failed proof
falls through to the ordinary `code_sha` refusal, naming `--accept-code-change` instead. A
resolution acceptance failure (the null band for `D00s`, the construction check for `D00bs`) is a
separate gate: it writes nothing but a `resolution.<eval_sha[:12]>.<kind>.rejected.json` diagnostic
and halts `halt:resolution <kind>` until `--accept-resolution <kind> WHY` is given at relaunch
(recorded in `lad.resolution_acceptances`).

**`EVAL_CARRY` — the knobs an eval must reproduce from its training window.** `run_phases.py` carries
**twenty** names into every eval env (`eval_env_for`; the source of truth is `run_phases.EVAL_CARRY`), and
`EVAL_CARRY_DEFAULTS` injects a value for the thirteen whose presets may be silent, so `run_meta.env_vars`
always records what the eval was actually asked for. The first seven (2026-09-19) are:

| key | default injected | why it is carried |
|---|---|---|
| `KRABBY_OMNI_FACING_OBS_CLIP` | — (every preset sets 0.6) | scoring a head on a raw 1.57-rad error against a ±0.6-rad training support is the defect that voided the 1c canary (Revision 4, cause 1) |
| `KRABBY_OMNI_SPEED_ELLIPSE` | — | it is the denominator of every speed ratio |
| `KRABBY_OMNI_ANG_VEL_MAX` | — | the yaw-rate cap the P-control saturates at |
| `KRABBY_OMNI_CLOCK_TURN_R` | — | the clock's turn radius |
| `KRABBY_OMNI_YAW_RANGE` | — | the spawn-yaw band |
| `KRABBY_OMNI_FACING_OBS_ENCODING` | **`"raw"`** | a `sincos` head scored under `raw` reads the wrong two channels |
| `KRABBY_OMNI_ANG_VEL_CLIP` | **`"0.2"`** | the dead band, which decides when the command is non-zero at all |

The thirteen added since, each default-off: the motion-quality knobs `KRABBY_OMNI_RELAY_HYST`,
`KRABBY_OMNI_STAND_HOLD`, `KRABBY_OMNI_STAND_PARK`, `KRABBY_ACTION_LPF_HZ`, `KRABBY_ACTION_LPF_OBS`,
`KRABBY_OMNI_STAND_OBS` (default `"0"`), `KRABBY_OMNI_CLOCK_HIDE` (`"0"`), `KRABBY_OMNI_CMD_OBS` (`"0"`),
`KRABBY_STD_PARAM` / `KRABBY_INIT_STD` (`"0"`), `KRABBY_OMNI_COMMAND_FRAME` (`"world"`), and the two body-frame-only
envelope keys `KRABBY_OMNI_BODY_ENVELOPE` / `KRABBY_OMNI_BODY_CAP` (`EVAL_CARRY_BODY_ONLY`: no default, never
carried by a world head). The values a head of record needs are in `policy/README.md` "Semantics the heads
trained under".

The two original defaults MUST equal the class-body values they stand in for (`facing_obs_encoding` `"raw"`,
`CrabHexOmniCommandCfg.clips.ang_vel_clip` `0.2`) and are pinned against the shipped cfg by
`tests/unit/test_crab_hex_omni_gate.py`. **`KRABBY_OMNI_CMD_POOL` is deliberately NOT carried and has
no default**: the pool is a SAMPLER knob (which command types a TRAINING window draws), while every
eval row's commands come from the manifest's own schedule. A candidate that changes a carried knob
declares it in its own `eval_carry`, and it reaches the eval through `eval_env_for`'s
`carry_overlay`.

**CPU-only tools** (`experiments/tools/`; usage in each module docstring; none starts Kit):

- `score_reference.py` — scores a `--reference-chain` run's screens against an older campaign's baseline through
  the driver's own `run_candidates.decide_pooled`; writes only `--json`.
- `replay_motion_terms.py --run-dir <suite__omni stamp> --out <dir>` — the offline reward-replay gate; writes
  `REPLAY_GATE.md` + `replay_gate.json`.
- `replay_stroke_posture.py {readout,income,gate,parity,pooled} ...` — offline replay of the stroke / posture math.
- `record_categories.py` (Isaac, a VIEWER) — per-category follow-cam video through the harness path. Every
  default reproduces the 2026-09-22 C1d recording (`crab_hex_omni_flat_walk/2026-09-22_11-58-07_seed3_X08_c6_A15pB/
  model_7996.pt`), not a head of record: to record the walker of record TDR pass `--checkpoint
  policy/h19_10_p3c_rodspeed_dr/model_31990.pt --eval-run <its suite__omni stamp>` with `KRABBY_PLANT=A15+B_hw1124` in
  the command's env (its REFS(TDR) reference stamp, `parkour/outputs/omni_plan/hw1124_H19/stand/main/phase2/lr/
  REFS_HW_a3b201c1/suite__omni/seed001/2026-11-29_11-59-39`, main checkout); to record the superseded c1 pass
  `--checkpoint policy/rt_11_p3b_rough/model_29500.pt --eval-run <its suite__omni stamp>` (its REFS(c1) reference stamp, `parkour/outputs/omni_plan/phase2/lr/REFS_RT_6d1f29be/
  suite__omni/seed001/2026-11-13_21-02-53`, main checkout; `--task` / `--policy-role` record the student); to record
  the legacy plant's TDR pass `--checkpoint policy/rsd_9_p3b_rodspeed_dr/model_28991.pt --eval-run <its suite__omni stamp>` (its REFS(TDR)
  reference stamp, `parkour/outputs/omni_plan/phase2/lr/REFS_RSD_TDR/suite__omni/seed001/2026-11-09_15-28-33`, main
  checkout); to record T* pass `--checkpoint
  policy/f19_8_p3b_payload180/model_25992.pt` with its own stamp (`parkour/logs/rsl_rl/gait_eval/omni_phases/F19/
  seed19_X08_p3b_A15pB/suite__omni/seed001/2026-10-22_16-32-02`).

### Gates

- **`gate_1a`/`gate_1b` (soft, short stages).** After 1a/1b the driver runs the flat canary
  (`slow__omni`) ONLY — no ring rows. **1a:** `fwd` hold walking-tripod ≥ 0.30 AND survival
  THROUGH the `fwd` hold ≥ 0.70. **1b:** `lat_l` hold ≥ 0.30 AND survival through `lat_l` ≥ 0.70.
  Survival through a hold = the share of episodes that reach the end of that hold
  (`survival_by_hold`, cut from per-episode `n_steps` at the manifest's hold ends) — NOT
  whole-schedule completion, which counts falls on the five holds a short stage never trained
  (2026-09-17: seed-3 1a halted at 0.09 completion with 0.93 survival through `fwd`; the gate was
  corrected and the run continued). Floors, not like-for-like bars — they exist so a from-scratch
  formation failure doesn't burn 1b/1c/2a-2b hours unattended.
- **`gate_1c` (the written formation gate, all three rows).** Walking-hold tripod **≥ 0.40 on
  EACH moving hold** (`fwd, lat_l, diag, back, move_turn`) AND completion **≥ 0.70** AND a
  turning-rate criterion on `turn_l90`/`turn_r90`: median **`yaw_progress_rate`** (the signed
  `mean(wz · sign(cmd_wz))` over the turning steps) **≥ 0.05 rad/s** on each — the earlier
  `yaw_rate_ratio × ang_vel_max` proxy was retired on 2026-09-17 after it read +0.28 rad/s on a head
  whose true net rotation was −0.025 rad/s (gait wobble) — AND a per-direction floor: median tracking
  ratio (`speed_ratio`) **≥ 0.3** on each of `lat_l`, `diag`, `back`, `move_turn`, so a forward-only
  walker cannot pass an omnidirectional formation gate.
- **`gate_facing` (2a/2b turn gate).** ENFORCED from 2a: median `yaw_progress_rate` >= 0.05 rad/s on each turn
  hold (the gate_1c turning criterion, re-checked after every phase-2 window). Facing PRECISION is WATCHED
  only (demoted 2026-09-18: closing a 90-degree turn to 0.30 rad in a 12-s hold needs >= 0.106 rad/s, above
  the plant's measured turn rate; the verdict message carries a `WATCH facing precision` note instead): median
  `heading_error_final_abs` **≤ 0.30 rad** on each turn hold (the 1c facing band, ±0.6 rad, is
  too narrow for this to be a fair test; 2a widens it to ±1.2).
- **The training-log translation floor (2026-09-18, every gate above).** On top of its own
  criteria, each gate requires the stage's TRAINING log to show
  `Metrics/base_parkour/track_ratio_mean ≥ 0.6` averaged over the last 500 iterations. Tripod and
  survival are gait and robustness metrics, not translation metrics: the seed-3 1b head passed its
  soft gate at 0.360 tripod / 0.96 survival while its speed tracking had already fallen to 0.406,
  and 1c then drifted to 0.245 unwatched. Seed-3 numbers: 1a **0.693 PASS**, 1b **0.406 FAIL**,
  1c **0.246 FAIL**. A missing number is a halt, never a skip. The eval-independent half of this
  matters on its own — the campaign's canaries were themselves defective (Revision 4, cause 1).
- **`dead_walker` (from-scratch early abort, 2026-09-18).** A from-scratch window longer than 1000
  iterations is killed at iteration 1000 if its its-800-1000 `track_ratio_mean` is below 0.5 — no
  walker is forming and the remaining 4000–7000 iterations buy nothing. The checkpoint is kept and
  the record is `--continue`-overridable, like a gate (1a formed a walker from scratch at 0.747 in
  exactly this budget, so the floor clears any run that is forming).
- **Watched, not enforced (any phase):** per-direction `speed_ratio` ≥ 0.5, `|duty A − duty B| ≤
  0.10`, cam `shaft_mean_abs_vel`, slip, knee saturation, `recap_frac`.

## Task 4 pipeline, payload, depth student and stand network

The policy of record's lineage (through T*) was produced by the M18 Task 4 pipeline,
[`experiments/2026-10-16_task4_pipeline/`](experiments/2026-10-16_task4_pipeline/README.md) (CLOSED; report
`REPORT_baseline_vs_final.md`). Its README is GENERATED by `experiments/tools/pipeline/report.py --readme` and
carries the full command block: `pipeline.py check | gen | lock | run | status | continue | gate`
(`experiments/tools/pipeline/pipeline.py`, the one entry point; driver stages run through
`launch_candidates.sh --reference-chain`), `distill.sh` (the depth student) and `report.py`. The play / eval /
student / stand-network commands for the heads of record are in [`policy/README.md`](policy/README.md). TDR, c31000 and
the RSD stand pair were then trained by the rod-speed DR campaign
([`experiments/2026-11-07_rod_speed_dr/`](experiments/2026-11-07_rod_speed_dr/REPORT.md)), which resumed T* and used
Task 4's recipe and thresholds (v1.2); c1, C1S and the SH_RT stand pair by the rough-terrain campaign
([`experiments/2026-11-10_rough_terrain/`](experiments/2026-11-10_rough_terrain/REPORT.md)), which resumed TDR on the
rough-terrain mix and re-paired the student and the stand nets with the same recipe.

- **Payload** (`config/crab_hex/payload_knobs.py`): `KRABBY_PAYLOAD_KG` (range `lo:hi`), `KRABBY_PAYLOAD_ZERO_FRAC`,
  `KRABBY_PAYLOAD_COM_XY`, `KRABBY_PAYLOAD_COM_Z` — a random deck mass / CoM event, TRAINING-only (not a policy
  input, not carried; every eval of record is at 0 kg unless a level file is added on purpose).
- **Phase-2 wall field:** `KRABBY_FLAT_TERRAIN_GEOM=field` + the `KRABBY_FIELD_*` family (`mdp/omni_terrain_knobs.py`;
  rule 2 above), the terrain `f19_6`..`f19_8` trained on.
- **Rough-terrain site geometry:** `KRABBY_FLAT_TERRAIN_GEOM=site` + `KRABBY_SITE_LADDER=rt` + `KRABBY_SITE_MIX` (+
  `KRABBY_SITE_DIFF`; `mdp/omni_terrain_knobs.py`, generator `parkour/parkour_isaaclab/terrains/omni/site_terrains.py`;
  rule 2 above): seven hazard kinds (slopes, hills, steps up, steps down, potholes, gravel, rubble) beside flat and
  field columns, the terrain c1 and C1S trained on, with the friction contract `KRABBY_RT_FRICTION=gravel:LO:HI`
  (ground combine `multiply` at mu 1.0; non-gravel mu = (b + 1) / 2 of TDR's buckets, gravel U(LO, HI); the privileged
  friction input reads 2 mu - 1). Both are default-off; the kind rows carry them in their own env block.
- **Depth student:** `Isaac-Crab-Hex-Omni-Student-v0` / `-Student-Play-v0` (4 depth cameras; play and eval need
  `--enable_cameras`; the harness's `--policy-role student`), runner `CrabHexOmniStudentPPORunnerCfg`
  (`crab_hex_omni_student`). The runner refuses the knobs in `omni_student_spec.STUDENT_RUNNER_KNOBS_REFUSED`.
  The ONNX I/O contract is `policy/h19_11_student/omni_student_io.json` (byte-identical to C1S's copy in
  `rt_12_student/`, c31000's in `rsd_10_student/` and F19's in `f19_9_student/`).
- **Stand network:** a second policy routed on stand holds beside the walker (`policy/h19_stand_net/`, beside TDR on
  `A15+B_hw1124`; the hw1124 stand stage `scripts/hw_p2_stand.py` composes the plant env per process); its eval rows,
  table test and video recorder are the stand-height campaign's scripts
  (`experiments/2026-10-13_stand_height/scripts/`: `sh_eval_rows.sh`, `sh_table_test.sh`, `sh_record_video.sh`,
  incl. zero-height mode); the exact commands are in `policy/README.md` "Evaluate it / watch it".

**The stand campaigns' script defaults are historical** (2026-10-25 note; the scripts themselves are pinned by
`2026-10-16_task4_pipeline/pipeline.lock.json` and the stand stamps, so they are not edited):

- `sh_record_video.py` / `.sh`: the built-in defaults (walker S1 s18, `--stand-ckpt` SH_T18, `--eval-run` the SH_T18
  hraise stamp) are the campaign's 2026-10-14 configuration, not the policy of record, and a default run is now
  REFUSED on `harness_sha256` (the reference stamp predates the 2026-10-15 / 10-16 harness edits). Record a pair with explicit `--checkpoint` / `--stand-ckpt` / `--eval-run` (for the superseded c1 + SH_RT, the
  SH_RT_6d1f29be_sh_s19 hraise es1 stamp; the pair of record TDR + SH_HW runs on `A15+B_hw1124`, so that
  recording also needs the plant in its own command env). Environment overrides of `sh_record_video.sh`: `SH_VIDEO_OUT` (default
  `parkour/logs/videos/sh_stand_height`), `SH_PY`, `SH_VIDEO_MEMORY_MAX` (24G), `SH_DDC`, `SH_DDC_MAX_GB` (80),
  `SH_UP_WAIT` (120 s), `SH_VIDEO_TIMEOUT`.
- `sh_core.STAND_NET_CKPT`'s comment still calls A-mask s17 "the stand network of record"; that held 2026-10-13..15
  only. It is now `superseded:` SN_Amask_s17 (sha 769cf253); the net of record is the manifest's `stand_network`
  (`h19_stand_net`).
- `sh_dagger.py` (no `--help`: `add_help=False`) also takes `--warm-start PATH --warm-sha SHA` (both or neither;
  default the pinned A-mask s17), and the env override `SN_WALKER_SPEC` (+ `SN_WALKER_CK` / `SN_WALKER_ST`,
  `P2_REANCHOR=1`) replaces the default walker S1 s18 by another (set by `pipeline.py walker_spec_env` for the stand
  stages beside T*). `sh_table_test.py` defaults likewise to S1 s18 + A-mask s17 (`--s1-ckpt`, `--stand-ckpt`); it
  also takes `--eval-run`, `--friction`, `--overwrite`, `--cam-eye` / `--cam-lookat` / `--quality` and
  `--rss-abort-gb`. For a table test beside TDR (the walker of record) export the walker spec first (`policy/README.md` "Evaluate it").
- `2026-10-11_stand_network/scripts/sn_record_video.sh`'s busy check predates the stand-height and `sn_table_test`
  scripts and does not see them: use `sh_record_video.sh` (its check covers both campaigns) or check
  `ps -ww -eo args` by hand first.

### Later knobs (2026-09-23 onward) the heads of record depend on

All default-off; unset = the earlier recipe. "Carried" = in `run_phases.EVAL_CARRY` (an eval must reproduce it).

| knob(s) | module | carried? | what |
|---|---|---|---|
| `KRABBY_OMNI_CLOCK_HIDE` | `config/crab_hex/clock_knobs.py` | yes | zero the clock obs columns (every head from c6x on: `1`) |
| `KRABBY_STD_PARAM`, `KRABBY_INIT_STD` | `config/crab_hex/motion_knobs.py` | yes | soft (tanh-bounded) policy std and its init (B: `soft`, `0.8`) |
| `KRABBY_ACTION_BOUND_LOSS`, `KRABBY_ACTION_BOUND_RAMP`, `KRABBY_ACTION_BOUND`, `KRABBY_ENTROPY_COEF`, `KRABBY_ACTION_RATE_W`, `KRABBY_PPO_HAND_DIAG` | `config/crab_hex/motion_knobs.py` | no | the B construction knobs (manifest `construction:`) and the phase-2 action-rate weight |
| `KRABBY_OMNI_MIRROR_IMAGES` | `config/crab_hex/omni_knobs.py` | no (runner-only) | mirror-loss image set (B: `fa`) |
| `KRABBY_OMNI_CMD_OBS` | `config/crab_hex/omni_knobs.py` | yes | `scalar` zeroes obs slots 8-9 (direction-blind command; heads of record: `0`) |
| `KRABBY_OMNI_COMMAND_FRAME`, `KRABBY_OMNI_BODY_ENVELOPE`, `KRABBY_OMNI_BODY_CAP` | `config/crab_hex/body_knobs.py` | yes (envelope keys body-only) | robot-frame command mode (heads of record: `world`) |
| `KRABBY_PAYLOAD_*` | `config/crab_hex/payload_knobs.py` | no | training-only payload event (above) |
| `KRABBY_FIELD_*` (+ `GEOM=field`) | `mdp/omni_terrain_knobs.py` | no (eval rows set their own `env:` block) | the phase-2 wall field |
| `KRABBY_SITE_MIX`, `KRABBY_SITE_DIFF`, `KRABBY_SITE_LADDER` (+ `GEOM=site`) | `mdp/omni_terrain_knobs.py` | no (kind rows set their own `env:` block) | the rough-terrain site geometry: seven hazard kinds on 10-level ladders beside flat and field columns (c1 / C1S trained on it) |
| `KRABBY_RT_FRICTION` | `mdp/omni_terrain_knobs.py`, `mdp/rt_friction.py` | no (set on training and gravel-eval rows only) | the friction contract (`gravel:LO:HI`; needs `site` + `rt`): ground combine `multiply`, one effective mu per env on every shape, privileged friction input `2 mu - 1` |
| `KRABBY_OMNI_STROKE_W`, `KRABBY_OMNI_CENTRING_W`, `KRABBY_OMNI_REWARD_SPLIT`, `KRABBY_OMNI_STROKE_CAT_W` | `config/crab_hex/stroke_knobs.py` | no | stroke / posture campaign knobs (closed, not adopted) |

## Eval harness

One harness serves all three tasks (`crab_hex_forward_task/scripts/eval_crab_hex_gait.py`); on a
`command_frame: world` row it never writes `vel_command_b` directly — it hands each step's
`(speed, dir, face)` to the command term's `schedule_hook`, which runs the SAME world→body
conversion and facing P-control training uses:

```bash
$PY parkour_tasks/parkour_tasks/crab_hex_forward_task/scripts/eval_crab_hex_gait.py --headless \
  --manifest parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/eval/scenarios_omni.yaml \
  --scenario slow__omni --checkpoint <model.pt>
```

Every head of record, phase 2 and payload included, plays and evaluates on
`Isaac-Crab-Hex-Omni-Walk-Play-v0` (the manifest's `play_task`); the depth student on
`Isaac-Crab-Hex-Omni-Student-Play-v0 --enable_cameras`. `Isaac-Crab-Hex-Omni-Teacher-Play-v0` exists but is not
the env any stamp of record was produced on. Harness flags for category-suite and omni rows (default off):
`--waves` / `--trained-categories` (category-suite rows), `--sample-actions` (diagnostic), `--canon` / `--canon-hyst`
and `--command-adapter` / `--adapter-turns` (omni only) — see `--help`. `scenarios_omni.yaml` (manifest
v2) has three LEGACY rows, each an 8-hold schedule — 8 s per hold except the two turn holds at 12 s, 80-s
episodes (a 90° turn to ≤ 0.30 rad needs ≥ 0.16 rad/s sustained in 8 s, above the plant's ~0.15–0.2
rad/s) — (stand, fwd 0.25, lat_l 0.22, diag 0.25, back 0.22,
turn_l90 (face +π/2), turn_r90 (a right 90° turn back to face 0, not an absolute −π/2 — that would
be a 180° swing and no hold is long enough), move_turn 0.22 while turning to face +π/2):

- **`slow__omni`** — flat canary, no `env:` block (frozen shape).
- **`light__omni`** — step onset: ring geometry at `0.05:0.2`.
- **`ring__omni`** — no `env:` block; the driver injects the ring at `0.20:0.70` at run time
  (the PLAN H convention).

A fourth row was APPENDED 2026-09-19 for the candidate ladder's curriculum chain (the three legacy
rows are byte-unchanged; the file's diff was `+50 / −0`):

- **`curriculum__omni`** — flat, no `env:` block, `role: teacher`,
  `Isaac-Crab-Hex-Omni-Walk-Play-v0`, 100 episodes, `env_seed 1`, `spawn_yaw: first_face`,
  `episode_length_s` **92.0**. **TEN** holds in the curriculum's own prefix-enabling order — `stand,
  fwd` (c1) · `lat_l, lat_r, back` (c2) · `turn_l90, turn_r90` (c3) · `move_turn, move_turn_r` (c4) ·
  `diag` (c5) — so stage `c<k>`'s eval reads exactly the capabilities `c<k>` has enabled, and the
  RETENTION check compares the previous stage's holds. 8 holds × 8 s + 2 turn holds × 12 s = 88.0 s +
  the 1.5-s prologue = **89.5 s**, margin 2.5 s. **WATCH telemetry only** at the curriculum-stage
  evals; scoring always stays on `slow__omni`. The header's "6 holds × 8 s + 2 × 12 s = 72 s,
  `episode_length_s` 80 frozen" arithmetic describes the three LEGACY rows and does not constrain a
  new one. Caveat: `move_turn_r` (0.22 m/s, dir 0, face 0) is a right-handed COUNTERPART of
  `move_turn`, not its reflection — its ellipse cap is the fore-aft 0.35 where `move_turn`'s is the
  lateral 0.25 — and a 90° facing change inside 8 s cannot close at ~0.15–0.2 rad/s, so
  `facing_by_hold[move_turn_r]` reads "never closed" by construction. Expected, WATCH-only, and never
  read as a handedness asymmetry.

`facing_metrics` adds `heading_error_rms`, `heading_error_final_abs`, `heading_error_max_abs`,
`settle_time_s`, `yaw_progress_rate` (the gate quantity), `net_yaw_rate_toward` (cross-check from the
unwrapped heading error), `yaw_rate_ratio` (wobble-sensitive, kept for continuity only), `n_turn_steps`;
`facing_by_hold` and `facing_error_rms` land in
`aggregate`. **Manifest shape is frozen** — do not add or remove an `env:` block on an existing
row after it has been evaluated once (process-state sensitivity flips same-seed outcomes between
two repeatable results); a new row may carry whatever it needs.

### Per-category evaluation (`suite__omni`, 2026-09-21)

A fifth manifest row, added for the candidate ladder's per-category evaluation plan
(`experiments/2026-09-19_facing_tracking_ladder/PLAN_2026-09-21_per_category_eval.md`), answers a
defect in the legacy rows above: their per-hold survival is a *prefix* survival (nested holds in one
episode), so a fall in an untrained hold contaminates every later hold's number, and a bearing sweep
like `move_turn` is scored even for a recipe that never trained it.

- **`suite__omni`** — `kind: category_suite`, no `env:` block. ONE Kit launch runs **ten waves**
  back to back; wave k puts EVERY env through `[settle 2 s, hold_k 12 s]` at 100 envs/wave (1000
  episodes total, `env_index = wave*100 + env`, the same 100 startup-randomised robots every wave),
  so each episode carries exactly one category's hold and a fall never contaminates another hold's
  number. Seven categories, ten holds (mirror pairs share a category and report `hand: l|r`):
  `stand` (1), `fwd`/`back`/`diag` (1 each), `side` (`lat_l`/`lat_r`), `turn` (`turn_l90`/`turn_r90`),
  `move_turn` (`move_turn`/`move_turn_r`). `turn_r90` and `move_turn_r` change MEANING relative to
  the legacy rows above: both are now a 90°-from-face-0 mirror of their left-handed twin, not the
  legacy nested "turn back to face 0". The harness re-seeds before every wave
  (`env.seed(env_seed*1_000_003 + wave)`) and resets between waves ON THIS ROW ONLY — every legacy
  row keeps its single-pass loop unchanged, because that reseed writes process state and this task
  is already sensitive to any env write after Kit startup (see the Caveats below).
- **New metrics** (world rows only, gated like `facing`; `gait_eval.metrics.hold_motion_metrics` /
  `travel_direction_metrics`): `motion` per hold (`speed_abs_mean_m_s, pos_drift_m, path_len_m,
  yaw_drift_rad, foot_lift_count, contact_churn_per_s, n_steps`) and `direction` per hold, commanded
  speed > 0 only (`direction_error_rad, cross_track_ratio, travel_speed_m_s`). On a suite row
  `aggregate.suite` additionally carries `hold_labels` (the 11-label union, `settle` first),
  `hold_of_wave`, `category_of_hold`, `hand_of_hold`, `n_by_hold`, own-hold `survival_by_hold`,
  `trained_categories` and **`by_category`** — `{c: {key: _stats}}` pooling BOTH hands' episodes of
  a category's own hold(s) (never a mean of hand medians), plus `by_hand: {l|r: {key: _stats}}`.
  `run_phases.summarize()` hoists this into `cat[c] = {n, n_env, survival, ratio, achieved_speed,
  tripod, facing_closed, yaw_progress, net_yaw, settle_s, heading_final, drift_speed,
  direction_error, cross_track_ratio, by_hand}` — the ids the decision rule and `ledger_cli` read as
  `cat.<c>.<key>` / `cat.<c>.by_hand.<h>.<key>` (`eval_categories.cat_id`).
- **`eval_categories.py`** (task root, outside `mdp/`/`config/`, hence eval-side): loads the command
  math and knob parsers BY PATH (no Isaac import). `trained_categories(env) -> TrainedCategories`
  reads a stage's COMPOSED training env and returns `decisive` (categories trained at ≥
  `POOL_FLOOR_SHARE` at full demand), `present` (share > 0) and `watch` (present − decisive, each
  with a note — `watch (reduced demand)`, `watch (one hand)`, `watch (below floor share)`); a scale
  edit (`{"*_turn": 0.3}`) demotes only the categories `TYPE_TO_CATEGORIES` maps that pool type to
  (`move_turn` alone, never `turn`), and `turn` is decisive for every recipe regardless of the FACING
  band or the `sincos` encoding (an annotation, `turn_annotation`, never a demotion). The two pure
  helpers every tool shares: `expand_rule(rule, decisive, present, *, absolute_units)` turns a
  `rule_version: 2` `decision_rule` into the flat `{blocks, guards, watch}` shape restricted to what
  the stage actually trains (a block with no decisive member is `N/A`, never TIE), and
  `composite_guards(screen, decisive)` computes `cat_tripod_min` (the min tripod over the decisive
  translation categories). `expand_rule_union` is the union of both unit systems, for resolution.
- **Decision rule v2.** `decision_rule.rule_version: 2` scores three blocks per unit system — F (the
  in-place `turn` hold), **F_mt** (the `move_turn` hold, its own block since the pass-1 review: the
  hold is infeasible by construction and is where the facing-vs-translation sacrifice is largest) and
  T (the four translation categories) — plus per-category `survival` guards, a `cat.move_turn.ratio`
  guard (the anti-sacrifice guard so a candidate cannot win F_mt by walking less), and the
  `cat_tripod_min` composite guard. Only a category's DECISIVE members and PRESENT `survival` guard
  reach a block/guard; everything else prints as a WATCH row with its `untrained`/`watch (...)` note.
  Stage floors (`floor: {kind: category_survival, min_new: 0.10, min_prev: 0.30}`) are a 99 %-band
  test per category, and milestones keep the CHARTER's three-row structure with the suite in place of
  `slow`. `eval_sha` (below) versions this row's schema against `code_sha`.

A sixth row, **`side22_25__omni`** (side-speed bisection, 2026-09-28), is the pre-registered side-speed gate row:
a `category_suite` with two `lat_l` waves at 0.22 and 0.25 m/s (plus the stand wave the driver's
`--trained-categories` needs). Two other manifests sit beside `scenarios_omni.yaml` in `experiments/eval/`:

- **`scenarios_omni_body.yaml`** — robot-frame rows (`manifest_version: 3`, `command_route: term`;
  `suite__omni_body`, `turnlevels__omni_body`, `grid__omni_body`, `field_{hard,light}__omni_body`,
  `ring_obst__omni_body`) for a `KRABBY_OMNI_COMMAND_FRAME=body` head, or a world head through
  `--command-adapter body_hold`; it is in `EVAL_PATHSPECS`, so it moves `eval_sha`.
- **`scenarios_gpu0_sidesweep.yaml`** — four report-only side-speed rows (`sidesweep{015,022,030,035}__omni`);
  gates nothing.

### Log dirs and eval root

- Training: `parkour/logs/rsl_rl/crab_hex_omni_{flat_walk,teacher,student}`
- Eval: `parkour/logs/rsl_rl/gait_eval/omni_phases` (the Task 4 driver evals under `omni_phases/F19/...` and
  `omni_phases/R18/...`)
- Task 4, stand-network and phase-2 outputs: `parkour/outputs/omni_plan/{task4,stand_network,stand_height,phase2}`
  (Task 4 row evals under `task4/<run>/lr/`, stand-net runs under `stand_{network,height}/runs/`, stand evals under
  `phase2/lr/<NAME>/`)
- Videos: `parkour/logs/videos/` (stand recorders: `sh_stand_height/`, `sh_table/`, `sn_stand_network/`, `sn_table/`)

## Viewing a checkpoint

**For a head of record use the play block in [`policy/README.md`](policy/README.md)** (the full carried env;
copied in "Policy of record" above). The minimal command below is only for checkpoints trained with the
class-default std and knobs (pre-B heads): a head of record built this way fails to load without
`KRABBY_STD_PARAM=soft`, and without `KRABBY_OMNI_CLOCK_HIDE=1`, `KRABBY_OMNI_FACING_OBS_CLIP=0.6` and the
0.35:0.35:0.25 ellipse it is silently fed inputs it never trained on.

No preset is required for a viewer (and none should be set unless you want its whole knob stack) —
but rule 2 above still applies: `KRABBY_FLAT_TERRAIN_GEOM=ring` must be exported explicitly, since
`apply_omni_ring_knobs` runs in every env cfg's `__post_init__` regardless of a phase preset.
Every other omni knob falls back to the command cfg's own defaults (`slot_probs 0.15:0.55:0.10:0.20`,
`speed_ellipse 0.35:0.25:0.25`, `facing_delta 0.2:0.6`, `ang_vel_max 0.3`, world-uniform direction).

```bash
cd "$R/parkour"
export KRABBY_FLAT_TERRAIN_GEOM=ring
$PY scripts/rsl_rl/play.py --task Isaac-Crab-Hex-Omni-Walk-Play-v0 \
  --num_envs 1 --real-time \
  --checkpoint <abs path to model_N.pt>
```

Phase-2 heads play on the same `Isaac-Crab-Hex-Omni-Walk-Play-v0` (the manifest's `play_task`). Add explicit `KRABBY_OMNI_*` knobs
(above) to view a specific slot mix, direction band or facing width instead of the defaults.

## RSI

On by default (`KRABBY_RSI_FRAC 0.2`, unlike the sideways task where RSI is off). The bank
(`rsi_bank_omni.npz`) merges reference states harvested from BOTH heads of record — the forward
2c teacher (`source=0`, body +x) and the sideways 2a teacher (`source=1`, body +y, left-leads) —
2000 frames each, sha256-pinned in `bundle.yaml`. Each frame is re-yawed to a sampled facing, its
world velocity rotated into the new frame, and its **first command staged** so the episode starts
on-command with zero facing error (`reset_from_reference_states_omni`; the RSI reset runs before
the command manager's own resample). Stage 1a draws only `source=0` frames, 1b only `source=1`,
1c onward `all`. See `experiments/2026-09-16_1805_omni_formation/RSI_BANK.md` for the harvest
commands, filters and provenance. **Backward travel has no RSI seed** — rotating a stored frame
never yields backward momentum; the campaign's backward hold is unseeded by design.

## Tests

Run with the Isaac venv interpreter from the checkout root (`$PY -m pytest ...`); `tests/unit/conftest.py` pins
imports to this checkout.

```bash
pytest tests/unit -k "crab_hex or travel_frame or parkour_command or exposure or policy_of_record or experiment_layout or gait"
# the Task 4 / stand-network / phase-2 suites the policy of record depends on:
pytest tests/unit -k "task4 or test_sh_ or test_sn_ or omni_p2 or omni_phase2"
RUN_CRAB_HEX_CFG_IDENTITY=1 pytest tests/integration/test_crab_hex_phase_configs.py \
  tests/integration/test_crab_hex_sideways_configs.py tests/integration/test_crab_hex_omni_configs.py -v
```

The pure suite includes the omni-specific modules (`test_crab_hex_omni_{command,observations,
rewards,mirror,rsi,ring_terrain,terrain_knobs,exposure,phases,gate}.py`, plus
`test_crab_hex_omni_{candidates,resolution,eval_categories}.py` for the candidate ladder — all three
load the tools/module by path and need no Isaac) plus the seam tests shared
with the forward/sideways tasks (`test_crab_hex_clock_speed.py`, `test_travel_frame_seams.py`,
`test_crab_hex_forward_seam_literals.py`, `test_crab_hex_gait_schedule.py`,
`test_crab_hex_gait_metrics.py`, `test_crab_hex_stability_metrics.py`,
`test_crab_hex_gait_eval_golden.py`, `test_experiment_layout.py`). The Isaac delta test
(`test_crab_hex_omni_configs.py`) asserts the omni-vs-forward config diff equals exactly the
documented delta and that the forward AND sideways config dumps are byte-identical pre/post.

## Caveats

- **Edge-avoidance is inert on both courses at these heights.** The recal2b2 height formulas
  (≤ 0.09 m at difficulty 1) never cross the mesh edge-detection trigger (0.12 m per pixel), so
  `reward_feet_edge` is a dead term on the forward corridor today and on the ring at this plan's
  heights too — pre-existing, not a regression; the both-axes mask is kept and proven correct on
  a synthetic block in the terrain unit test.
- **`reach_obst`/`block_steps_mean` are watched-only telemetry, never gated.** The shipped knob
  loop pins every sub-terrain's `noise_range` to (0.02, 0.02) at 1a and 2a+ alike, so the disc
  roughness is −0.030…+0.025 m at every difficulty and `block_height_tol_m` 0.03 produces NO
  false-positive block pixels from roughness (measured on the real decorated ring at d ∈ {0.05,
  0.2, 0.7} — see `mdp/omni_exposure.py`); the residual bias is under-reporting at 1a, whose lowest
  blocks (2.25–3.3 cm) sit at the tolerance. Tracked for trend, never a promotion or gate signal.
- **Facing has no reference cell.** Neither the forward nor the sideways head has ever commanded
  a world facing target, so the decision table's facing columns are blank by construction for the
  hard-coded forward/sideways reference rows — there is nothing to recompute.
- **The 4-image mirror roughly doubles the symmetry-loss forward-pass cost** per PPO update (4
  images here vs. 2 for the forward/sideways tasks) — expect omni windows to run somewhat slower
  than the naive per-iteration budget suggests.
- **Backward travel has no RSI seed** (see the RSI section above) — allowed, just unseeded.
- Ring obstacle numbers and the 8-hold (6×8 s + 2×12 s) canary schedule are not comparable to the corridor
  rows or the 3×10 s schedules of the forward/sideways tasks; compare only within this campaign.
  The per-hold walking tripod and per-direction `speed_ratio` are the like-for-like cells against
  the forward/sideways reference rows.

## See also

- [`crab_hex_forward_task/README.md`](../crab_hex_forward_task/README.md) — the shared onboarding
  doc (environment setup, plant, the full MDP reference) and the forward task's own train/eval
  commands.
- [`crab_hex_sideways_task/README.md`](../crab_hex_sideways_task/README.md) — the other sibling;
  its 2a teacher head is one of this task's two RSI sources.
- `docs/crab-hex-forward-policy-config.md` — the shared config reference; its `KRABBY_PHASE` row
  names all three preset variables.
- This package's first campaign CHARTER
  (`experiments/2026-09-16_1805_omni_formation/CHARTER.md`) — the question, hypotheses, held-fixed
  list, gates, decision table and caveats for the formation campaign, CLOSED at its 2b decision
  point; `RSI_BANK.md` in the same directory has the harvest provenance, and
  `ANALYSIS_1c_failure_2026-09-18.md` / `replay_reward_economy.md` are the evidence behind
  Revision 4.
- The candidate ladder's CHARTER
  (`experiments/2026-09-19_facing_tracking_ladder/CHARTER.md`) — the five mechanisms with their
  numbers, the decision rule and resolution policy verbatim, the measured `D00` half-widths every
  decision is standardised by, the ranked candidates, the milestones, the speculation/squash
  protocol and how to confirm, overrule, decide or resume; `candidates.yaml` beside it is the
  machine-readable specification.
- `experiments/lit-review-omnidirectional-gait-formation.md` — the verified literature review
  (command spaces, turning in sprawled hexapods, the stand-still optimum) that the ladder's
  mechanisms 2, 3 and 5 cite.
