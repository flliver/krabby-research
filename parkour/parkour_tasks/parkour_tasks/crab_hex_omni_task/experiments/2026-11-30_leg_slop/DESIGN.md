# Leg slop: build spec for PLAN step 2 (2026-11-30)

The interface both builders follow. PLAN.md (rev 2) says what and why; `results/slop_params_v0.json` (step 1) has the
numbers. Branch `robot-stand-network-retrain-leg-slop` @ 0809db28 (worktree `keen-bhaskara-c448d0`). Paths below are
relative to `parkour/parkour_tasks/parkour_tasks/` unless they start with `tests/`.

## 0. Invariants (both builders)

1. **Default-off, bitwise.** With no `KRABBY_DR_SLOP_*` variable and no `SH_RUNNER_OBS`, every config, action, joint
   target, gain, observation, RNG stream and log line is bit-identical to 0809db28. No draw from the global CPU or CUDA
   RNG streams when on either (a private generator, the `rod_speed_dr.py` pattern), so arming slop does not shift any
   other reset event.
2. **Typo guard.** Any `KRABBY_DR_SLOP*` name not in §1's table is refused at config time, as `dr_knobs` refuses an
   unknown `KRABBY_DR_ROD*`.
3. **Provenance.** Every armed knob, its parsed range and per-reset summaries of the realized draws go to
   `extras["log"]` keys (`SLOP/...`), the rod-speed DR pattern, so step 4 can read the dose back.
4. **No Isaac in tests.** Unit tests are CPU-only (fakes, as `tests/unit/test_rod_speed_dr.py`); Kit runs are steps 3-4.

## 1. Knobs (builder A parses; builder B whitelists them in the stand specs)

Unset = that effect off. `lo:hi` ranges; draws are per env at every reset, from a private CPU generator seeded from the
env seed + a new salt, reset envs only, env-id order.

| Variable | Unit, draw | Per | Effect (PLAN §1) |
|---|---|---|---|
| `KRABBY_DR_SLOP_KV` | N/m, log-uniform | leg | #1 soft series spring (vertical-equivalent at run 8's pose; §2) |
| `KRABBY_DR_SLOP_RATIO` | knee/hip rod-axial stiffness ratio, log-uniform; default 1 when KV is set | leg | #1 split |
| `KRABBY_DR_SLOP_ZETA` | damping ratio, uniform; default 0.5 when KV is set | joint (hip, knee) | #1 damping |
| `KRABBY_DR_SLOP_PLAY` | rod-pin lash, mm, full width, uniform (CHARTER S2-a; was toe inches) | joint | #6 pin play (dead band, §3.4) |
| `KRABBY_DR_SLOP_YAW` | counts full width (3.0 deg / 26.5 counts), uniform | leg | #4 yaw backlash (§3.5) |
| `KRABBY_DR_SLOP_HOME_HIP` | counts, \|d\| uniform in [lo, hi], random sign | joint | #2 hidden offset |
| `KRABBY_DR_SLOP_HOME_KNEE` | same | joint | #2 hidden offset |
| `KRABBY_DR_SLOP_TOE` | inches the toe hangs LOWER, uniform | leg | #3 hidden offset pair (§3.3) |
| `KRABBY_DR_SLOP_DEADZONE` | counts half-width, uniform | joint | #5 (§3.6) |
| `KRABBY_DR_SLOP_BREAKAWAY` | s delay, uniform | joint | #5 |
| `KRABBY_DR_SLOP_RAMP` | s to rated speed, uniform; default 0.5 when BREAKAWAY or DEADZONE is set | joint | #5 |
| `KRABBY_DR_SLOP_ROD_OBS` | `1` | env | hip/knee joint obs = the rod-side (encoder) angle (§3.7) |

Mass (#7) is the existing `KRABBY_DR_MASS=lo:hi` (kg added to the body link at startup, per env): 128-159.3 kg total =
`-31.3:0`. Hip counts per mm 5.27336 (`HW_FIT_2026_11_24["hip_cpm"]`), knee 5.33 (`HALL_COUNTS_PER_MM`); the
DEADZONE / HOME counts convert to rod metres with these.

## 2. Spring (#1): numbers

Per leg, from the drawn `kv` and `ratio`, with the per-leg constants at run 8's stand pose (`slop_params_v0.json`:
`stiffness.run8_jz_m_per_rad` = (jh, jk), `stiffness.run8_rod_arm_m_per_rad` = (rh, rk)):

    k_rod_hip = kv * (jh^2 / rh^2 + jk^2 / (ratio * rk^2))
    k_hip     = k_rod_hip * rh^2            [N*m/rad]
    k_knee    = ratio * k_rod_hip * rk^2
    omega_n   = sqrt(kv / (159.3 / 6))      [stance heave, rad/s]
    d_j       = k_j * 2 * zeta_j / omega_n  [N*m*s/rad]

Embed the 6 x 4 constants in `slop_dr.py` with a unit test that re-reads them from the json. Write the gains to the
implicit hip and knee drives of the reset envs (`write_joint_stiffness_to_sim` / `write_joint_damping_to_sim`,
`env_ids`); the right-leg knee sign flip does not change a gain. Centre (kv 5000, ratio 1): hip ~1160-1440, knee
~385-530 N*m/rad (step 1).

## 3. Physics in `crab_hex_forward_task/mdp/parkour_actions.py` (builder A)

Frames: the **encoder frame** is what `_hip_rod_len` / `_knee_rod_len` already hold (the rod the net commands and the
encoder counts). The **physical** joint target adds the hidden offsets. Today `theta_h_tgt` / `theta_k_tgt` are both.

### 3.1 Physical target (per substep, in `_apply_pitch_linkage`)

    theta_h_enc  = hip_angle_from_length(hip_rod)                       # = today's theta_h_tgt (obs, §3.7)
    theta_h_phys = hip_angle_from_length(hip_rod + dL_hip) + dth_toe_h + dth_rest_h
    theta_k_enc  = knee_angle_from_length(knee_rod, theta_h_enc)
    theta_k_phys = knee_angle_from_length(knee_rod + dL_knee, theta_h_phys) + dth_toe_k + dth_rest_k

`dL_*` = HOME counts / counts-per-mm (#2; clamp the physical rod to the window). `dth_toe_*` (#3) and `dth_rest_*`
(§3.2) are per-leg constants for the episode. The velocity feed-forward keeps today's formula on the encoder rod.
Knee angles in left convention, times `_knee_sign` when written, as today.

### 3.2 Rest angle (hanging map, PLAN B5)

So a hanging leg settles at the map angle: `dth_rest_j = tau_act_hang_j / k_j`, with `tau_act_hang` = the actuator
torque that holds the hanging leg at the net's neutral (step 1: hip -17.0, knee +0.97 N*m, left convention;
`slop_params_v0.json` `hanging`). Only when KV is set (with rigid gains it is < 0.1 deg; leave it 0).

### 3.3 Toe drop (#3)

Per leg, a toe drop dz (m, lower) becomes `(dth_toe_h, dth_toe_k) = J^-1 (0, -dz)` with J the 2x2 leg-plane toe
Jacobian d(u, z)/d(th, tk) at the net's neutral (sh_kin `toe_uz`; neutral hip -1.658 deg, knee +11.273 deg, left
convention). Embed J^-1 with a test that recomputes it. Left convention; right legs flip the knee sign when written.

### 3.4 Pin play (#6): a target-shifted dead band on the implicit drive

Step 1 (a): 38 % of the drawn joint stiffnesses exceed the explicit-stable 2000 N*m/rad, so an explicit actuator is
out. Realize play on the existing implicit drive by re-anchoring its target each substep:

    e = theta_phys - theta_live
    |e| <= b : position target = theta_live, velocity target = omega_live   (no spring torque inside the band)
    else     : position target = theta_phys - b * sign(e)                    (continuous at |e| = b)

b (rad, half-width) = 0.5 * PLAY_mm / 1000 / arm_j, arm_j = the run-8 rod arm |dL/dtheta| (CHARTER S2-a, after the
physics review: the vertical-toe form gave the knee a 10.6 deg band at 1 in). This is
passive (inside the band the implicit spring acts as a k*dt drag), so it is stable at any k. Works with rigid gains too.

### 3.5 Yaw backlash (#4)

The same target shift on the Body_Hip follower (`apply_actions`, `_cam_hip_joint_ids`): e = theta_hip(shaft) -
theta_live, half-width b = 0.5 * YAW_counts * (3.0 / 26.5) deg. The cam itself and the yaw observation are unchanged.

### 3.6 Dead zone and breakaway (#5), in the rod slew, per joint

State per env x joint: `moving`, `t_wait`, `v_frac`, plus per-episode draws `dz` (half-width, m), `delay`, `ramp`,
`stop_frac ~ U(0, 1)`. Each substep, with `err = lam_cmd - rod` (encoder frame, after the LPF):

    not moving: |err| > dz -> t_wait += dt; t_wait >= delay -> moving, v_frac = 0
                |err| <= dz -> t_wait = 0                                  (no motion inside the dead zone)
    moving:     v_frac = min(1, v_frac + dt / ramp); step = clamp(err, +-max_step * v_frac)
                stop (moving = False, v_frac = 0, t_wait = 0) when |err after| <= stop_frac * dz or err changes sign

`max_step` is today's (rated speed x dt x the rod-speed DR scale). The fault hooks keep their place after this gate.
DEADZONE unset and BREAKAWAY unset = today's slew exactly.

### 3.7 Rod re-sync after a reset

The first substep after a reset sets the encoder rod from the live (physical) joint by inverting §3.1:
`hip_rod = hip_actuator_length(theta_live_h - dth_toe_h - dth_rest_h) - dL_hip` (clamped), knee likewise at the
inverted hip angle. So a written start pose is the PHYSICAL pose and the encoder reads it minus the offsets, as on the
robot; start code (`sh_starts.py`) needs no change and table-start clearance stays physical. Expose
`self.hip_rod_angle` and `self.knee_rod_angle` (encoder-frame angles, joint sign applied, (N, 6)) after each substep.

### 3.8 Rod-side observation (`crab_hex_forward_task/mdp/observations.py`)

`KRABBY_DR_SLOP_ROD_OBS=1`: a hook beside the stress / fault hooks (before the scales and the history push) replaces the
hip-pitch and knee columns of `joint_pos_delta` with the action term's encoder-frame angles minus the default joint
position (the live joint while a rod re-sync is pending). Joint velocities stay live. Cams, yaws and everything else
unchanged.

### 3.9 Knob parsing and wiring

New `crab_hex_omni_task/config/crab_hex/slop_knobs.py` (the `dr_knobs.py` pattern): parse, refuse typos / malformed
ranges / out-of-domain values (KV > 0, RATIO > 0, ZETA in (0, 2], PLAY >= 0, ...), write a plain dict to the action
cfg attribute the action term reads, wired from `omni_knobs.py` beside `apply_dr_knobs`, whitelisted where `omni_knobs`
re-exports. Record the armed knobs where `experiments/tools/realized_plant.py` records the plant. The forward-task env
cfg must also accept them if the stand pipeline builds through it; check which cfg the stand harnesses build.

## 4. Runner-faithful stand-net inputs, D4 (builder B)

Source of truth: `git show f8699f9f:parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/{obs.py,layout.py}`
and `.../runner/config/runner_settings.json` (branch `stand-net-robot-runner`, not on this branch). Read only.

- New `crab_hex_omni_task/experiments/2026-10-13_stand_height/scripts/sh_runner_obs.py` (torch, no Isaac): a
  `RunnerObs` that takes the env's (N, 1149) obs, `h_cmd_limited` (N,), the env's `common_step_counter` and the
  episode-start mask, and returns a new tensor with every column the runner synthesizes set to the runner's value, in
  the current frame AND in all 10 history frames: commands 5-10 = 0; tile flags 11-12 = (0, 1); lin vel 13-14 = 0;
  15-16 = 0 (sh_core then writes the current frame's col 15 as today); cam and hip-yaw positions = 0; all 24 joint
  velocities = 0 (`joint_vel: zero`); IMU 0-4 = 0 when `imu_mode` is `zeros` (untouched when `live`); heights (108) =
  clip(h_cmd_limited - 0.3, -1, 1), all equal, refreshed when `common_step_counter % 5 == 0` or on an env's episode
  start, held otherwise (per-env state); priv_explicit = (0, 0, 0, then the runner's zeros); priv_latent = the runner's
  pins (mass 88.5, CoM 0, friction 1.0, `PRIV_TAIL`). Hip/knee angles, last action and the contact proxy are left as
  the env gives them (sh_core's mask handles 65-88). Idempotent within a step.
- Freeze the runner's constants (pins, `PRIV_TAIL`, column layout, settings `imu_mode`/`joint_vel`/`last_action_cams`/
  `tile_flags`) in the module with the source commit, plus a CPU parity test: fixture rows made by the runner's own
  `ObsBuilder` (run once from a temp checkout of f8699f9f under the scratchpad, saved as a small json/npz fixture in
  `tests/unit/fixtures/`), compared column by column with `RunnerObs` on the same angles / IMU / h.
- Arming: `SH_RUNNER_OBS=zeros|live` (the IMU mode; unset = off). `sh_core` builds one armed object per process
  (`sh_core.arm_runner_obs(env)` called once by each harness after it builds the env) and `stand_net_input` applies
  it before its existing work when armed; nothing changes when unset. Harnesses: `sh_eval_crab_hex_gait.py` (rows),
  `sh_table_core.py` / `sh_table_test.py`, `sh_dagger_core.py` / `sh_dagger.py`. The walker (S1) never sees D4. Every
  run record (run_meta / table record / DAgger record) carries `runner_obs: {mode, source: f8699f9f}` or null.
- Stand specs: `sn_dagger_spec.py` (expected KRABBY set) and `sh_dagger_spec.py` (`cfg_reasons`) accept the §1 knobs
  and `KRABBY_DR_MASS` when the run's spec names them, and still refuse anything else; the table test (which takes
  KRABBY_* from its eval stamp, `sh_table_test.py:447-453`) passes them through from a slop stamp and records them.

## 5. Tests (`tests/unit/`)

- Neutrality: knobs unset -> parsed cfg, action-term state and a stepped fake actuator bitwise equal to today.
- Spring numbers (§2) and J^-1 (§3.3) against the json / sh_kin; dead band continuity (§3.4); dead zone and breakaway
  state machine (§3.6) on a 1-D fake; re-sync inverse (§3.7) round-trips; typo / malformed refusals; private RNG
  (global streams untouched).
- D4 parity (§4) and its default-off neutrality in `stand_net_input`.
- Run the stand / sn / sh / rod-speed / dr-stress / hw1124 suites plus the new files; report pass/fail counts.
