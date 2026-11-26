# Stand-net robot test: the laptop runner (A1-A3) — report

REQ run1, 2026-11-26. Branch `stand-net-robot-runner`: f6a19e90 (robot-stand-network-retrain) with fw2's 0b2ccfe4 merged (tree 5eb2fafe, as the card said). Desktop only. CPU only throughout; no Isaac, no hardware, no downloads.

**Results.**
- **A2 passes in both desktop venvs.**
  - The golden reproduces: cams within 1.53e-5, hips and knees within 4.8e-6, and the deadband's zero pattern matches exactly on all 570 stand rows.
  - At pinned neutral rows, model_1500's largest hip or knee residual is 0.022, against the gate of 0.1.
- **A3 passes 38 of 38 checks.**
  - Every abort rule fired, and every exit the runner survives sent H.
  - No T went out after any H until the operator re-armed.
  - The bridge matched the oracle within 0.9 counts.
  - The plant, set to the oracle's 0.80 m counts, read the posture map back with SIDE applied.
- **Unit tests:** 50 pass in isaac_venv; 48 pass and 2 skip in fwtest-venv.
- **The code review:** see "Code review" below.

## What was built, and where

All paths are under `experiments/2026-11-26_stand_net_robot_test/`.

| Path | What |
|---|---|
| `PLAN.md`, `AUDIT.md` | The spec, copied unchanged (first commit). |
| `runner/stand_runner.py` | The CLI the laptop runs: `--session`, `--settings`, `--port`, `--ckpt`, `--out`. |
| `runner/snr/` | The runner package. Its runtime imports are torch, numpy, pyserial and this repo. It uses no POSIX-only API (msvcrt console on Windows). |
| `runner/snr/netpath.py` | The net path: sh_dagger_core / sh_core / sn_common loaded by path, after the plant variables are set with setdefault; `activate_phase` is not called. It refuses unless `H_SETTLED == 0.9134`, and forces sh_core's lazy sh_kin / q-table / R loads at start. The rsl_rl shim is installed only when rsl_rl is absent. Policy classes load through a synthetic package over `parkour/scripts/rsl_rl/modules` (as audit probe P1 did). The checkpoint sha256 is checked before `torch.load`. The forward is `stand_net_input` → `act_inference(hist_encoding=True)` → `stand_action(deadband 0.25)`. |
| `runner/snr/obs.py` | The 1149 row in the env's layout (observations.py:285-334). Every synthesised input is a `Pins` field. |
| `runner/snr/kin.py`, `bridge.py` | Counts ↔ angles through the refit-v4 maps, and action → T through `sh_kin.angles_from_action`. The finite check, envelopes and change limit live here too. |
| `runner/snr/telemetry.py`, `monitor.py` | The parser (`LEFT ;` / `RIGHT;` prefixes, raw counts, SENS, ERR, boot/role lines, IMU) and every PLAN abort rule. |
| `runner/snr/link.py`, `recorder.py`, `console.py` | The SDK with a tee on its port: every RX/TX line goes to `raw.log` with a host timestamp. Also `steps.jsonl` (obs, raw net output, routed action, T values, telemetry incl. current), `events.jsonl` (every prompt, answer, confirmation, abort and gate), and the H-key console. |
| `runner/snr/runner.py`, `steps.py` | One process, one port. The service loop, the start sequence, the shadow / hold / run modes, re-arm and re-home, and the B2-D3 step tools. |
| `runner/config/` | `agent_SH_HW1124_FT_s19.json` (from agent.yaml, sha256-pinned), `runner_settings.json` (all thresholds, with the provisional ones listed), `session_template.json` (the six B1 strokes), and `make_agent_json.py` (desktop only). |
| `runner/a2/a2_port_check.py` | A2: golden, neutral rows, sweep → `results/a2_<venv>.json`. |
| `runner/a3/` | A3: `plant.py` (the 18-joint kinematic plant), `host.py` (three-board PTY host), `drive_runner.py` (the runner as a child process), `rehearse.py` (scenarios and checks) → `results/a3_rehearsal.json`. |
| `runner/OPERATOR_SHEET.md` | The one page for A4. |
| `runner/probe_refs/` | The audit's probe scripts, copied for reference (their paths still point at the audit tree). |
| `tests/unit/test_stand_runner_{obs,net,bridge,monitor}.py` | Unit tests. |

## A2: offline port check (both venvs)

Command: `CUDA_VISIBLE_DEVICES= <venv>/bin/python runner/a2/a2_port_check.py`.

| | isaac_venv (real rsl_rl) | fwtest-venv (shim) |
|---|---|---|
| Golden, 570 stand rows (model_100) | cam 1.51e-5, hip/knee 4.29e-6, zero pattern equal (6484 zeroed) | cam 1.53e-5, hip/knee 4.77e-6, equal |
| Neutral 0.80 m: steady max residual | 0.0220 | 0.0220 |
| Neutral 0.85 m | 0.0193 | 0.0193 |
| Neutral 0.9134 m | 0.0198 | 0.0198 |
| Gate (< 0.1) | PASS | PASS |

The cam outputs at neutral are under 0.012 in magnitude.

At neutral each knee residual is −SIDE × its hip residual, for example hips (−0.0001, −0.0131, …) and knees (0.0001, −0.0131, …). That is the structure of R_h's labels.

**Sweep** at 0.9134 m (the first value whose largest hip or knee residual reaches 0.25):
- **Heights bias ±0.3 m:** none. The worst is 0.165 at +0.3.
- **Body velocity x / y ±0.8 m/s:** none (≤ 0.052).
- **Mass:** exits at 20 kg (0.317) and at 0 (0.362). It reaches 0.239 at 159 kg and 0.157 at 60 kg. 80-100 kg stays ≤ 0.041.
- **Tile flags:** (0,1) gives 0.0198 and (1,0) gives 0.020. The invalid combinations give 0.18 at (0,0) and 0.12 at (1,1).
- **IMU roll / pitch ±0.2 rad, yaw rate ±1 rad/s:** none (≤ 0.074).
- **Yaw-rate command ±0.3:** none.
- **Per-joint pose errors ±20 / 40 / 59 edges, every hip and knee, one at a time:** none. The worst is 0.174 at 0.9134 m and 0.118 at 0.80 m.
- **Observation choices**, on a 0.9134 → 0.80 → 0.9134 ramp with the joints one step behind:
  - default: 0.0345;
  - joint velocity by finite differences: 0.0369;
  - zero last-action cams: 0.0345;
  - a 1-step action delay: 0.0345;
  - history column 15 set to the encoded height: 0.0345.

  These choices change the row, but they move the net output by at most 6e-5. The stand mask covers the last action everywhere except the estimator's input (columns 65-74).

## A3: firmware-in-loop rehearsal (fwtest-venv)

Command: `CUDA_VISIBLE_DEVICES= fwtest-venv/bin/python runner/a3/rehearse.py --out <dir>`. It took 300 s, with 8 runner sessions.

**Setup.**
- The copied `libkrabby_host.so` (from jolly-boyd at 0b2ccfe4, sha256 e0a3e83a…) runs the hallcal-1125 sketch on three boards.
- Each session runs B1's full C on the plant first. Its `KNEE … travel=` lines (765, 785, 801, 770, 790, 780) become the session strokes.
- The runner runs as a child process on the PTY and is answered through stdin.
- C SEEK runs at 4× real time and everything else at 1×.

**Gate results.**

| Check | Result |
|---|---|
| Bridge round trip vs oracle (firmware target − oracle, through the firmware's own T arithmetic) | **0.80 m:** hips −0.9, knees +0.5. **0.9134 m:** hips −0.5, knees +0.5. All within ±2. |
| Plant at the oracle's 0.80 m counts → observation | Hips −0.1998 (want −0.1993). Knees +0.1805, −0.1802, +0.1805, −0.1829, +0.1829, −0.1828 (want ±0.181, signs = SIDE). |
| Version check, stroke check at Neutral, homes recovered (all nonzero) | pass |
| Shadow sends no T; hold re-sends one fixed set (31 T in 3 s at 10 Hz) | pass |
| Operator H in run mode | H on the wire after 10 ms; 0 T until re-arm |
| ERR line / boot banner / ROLE line / SENS E→x / NaN position | abort, H on the wire after 13-55 ms, 0 T after |
| Boot banner + ROLE_HINT before C SEEK | ignored (the rule is armed only after C SEEK) |
| LEFT telemetry silenced | `telemetry_age` at 153 ms; H after 124 ms |
| Runner process stopped for 0.35 s (SIGSTOP) | `loop_stall` 353 ms on resume |
| Hip driven backwards (plant reversed) | `wrong_way`: error 79 > planned 50 + 20 + 6 |
| Hip teleported to 595 on the table | `envelope` (with `wrong_way`) |
| Blocked hip on a **step** target (B2's 120-edge step) | `pre_stall` at 0.69 s; no ERR STALL followed and SENS stayed E (home kept) |
| Blocked hip on a **ramped** target (0.9134 → 0.80) | `pre_stall` came **first**, not ERR STALL (see findings) |
| Re-home after the stalls (`home`) | pass |
| C1 timed jogs | J at 80 / 100 / 128 / 150, H after 0.50 / 0.51 / 0.50 / 0.50 s; no abort; the loaded T step broke away at PWM −62 |
| Tilt at the parser (floor, live IMU) | `tilt` roll 0.150 |
| Commanded hip below the floor band (`run 30 0.62`) | `bridge` abort at 334.6 |
| Leg spread (floor, threshold 30 for this session, one hip at 40 % speed) | `leg_spread` 33 > 30 |
| Floor residual (threshold lowered to 0.015 to exercise the plumbing) | abort on the first net step; 0 T sent |
| Exits: `quit`, SIGTERM, SIGINT, unhandled exception | H sent on each |
| SIGKILL mid-move | No H. FLHL went on from 485 to 438 against its last target of 419 (19 short = the stop band): the last T stays in force. |
| Knees with a 75-PWM breakaway on the ramp | all six knees ERR STALL at 1.6 s; the runner aborts on the ERR line |

**What A3 cannot show.**
- **No timing:** sim time runs 1× here (4× during C), with no baud limit and no USB jitter.
- **No force and no load.**
- **The plant's motion is a model:** a 60-PWM breakaway and 2× the measured unloaded hip speed.
- A hard kill leaving the last T in force is the firmware's behaviour; A3 shows it, it does not fix it.
- **The host sim shares one digital/PWM pin record across the three boards.** So the telemetry EN fields are shared-pin values, and the plant reads a joint's PWM with `three_board_actuator_command_pwm`, falling back to the joint's last telemetry PWM (≤ 60 ms old) when the shared EN pin reads LOW. In the main session that happened on 964 joint-ticks. This is a sim limitation, not the robot's.

## Findings for Nick (from A2 / A3)

1. **A joint at rest 20-59 edges off its target never moves.**
   - The T loop gives it PWM = error, below a ~60-80 breakaway, and the firmware quiet-stops it after 3 s with no ERR line.
   - In A3 a hip resting 24 edges short of Neutral stayed there, so the runner's Neutral check stopped and asked.
   - This is decision D4's "breakaway PWM floor for T". It bears on B2's reliable step, the B5 / D3 settled gates, and every small correction.
2. **On the 0.08 m/s ramp a knee with a 75-PWM breakaway stalls before it moves**, and all six did in A3. With 60 it just breaks free. AUDIT 10 predicted this; B5 measures it.
3. **On a ramped target, the runner's pre-stall H beat the firmware's ERR STALL in sim**, so the home was kept, against PLAN's expectation. The margin is about 0.1 s, so it is timing-dependent. On the robot, assume the firmware may still trip first.
4. **On the floor, an ~80-edge lag on one hip pushes the net's residual to 0.25.** The residual abort then fires before a 60-edge leg-spread rule. The leg-spread threshold matters only below that lag.
5. **The hips lag the height command by about a second** (breakaway, then Kp = 1 PWM per edge). The leg-spread rule therefore watches until every hip has stopped driving, not only while the target moves.

## Deviations from PLAN or the brief, and why

- **Cams and hip-yaws interleave, against the brief's table.** The brief lists cams at 17-22 and hip-yaws at 23-28. In the env's joint order they interleave: hip-yaw at 17+2i, cam at 18+2i. The smoke-capture rows confirm it, and so do sh_dagger_core's `CAM_COLS`. Both are exactly 0 here, so no value changes.
- **Neutral = the posture map at 0.9134 m through the bridge:** hips T 0.500, knees 1 − 389.5/S (0.491-0.514). It is not the SDK's flat 0.5, so the net starts at its own neutral.
- **Added triggers, both marked provisional:**
  - FRONT telemetry age (default 0.5 s, above the 391 ms maximum in the traces);
  - UNKWN-role telemetry, as a role line.
- **The loop-stall rule fires on service-loop gaps or tick lateness above period + 100 ms** (AUDIT 5: relative to the period).
- **Table envelope (AUDIT 15):** a commanded hip above 560 is **clamped** to 560 and logged. A measured hip above 560 + 20 is an **abort**. On the floor, a commanded or measured hip outside 337-594 is an abort. **There is no knee envelope**; D6 sets none.
- **The version check takes per-board expected strings.** The host build answers `dev-local|-|-`, because the sim's followers never answer V. The robot default is hallcal-1125 / 6cb51640 on all three boards.
- **Neutral also stops and asks if any joint settles outside the stop band.** This is a runner addition. It is what finding 1 tripped.
- **"Settled rows" count only telemetry frames from after the command.** A3 caught Neutral passing on stale frames from before the T went out.
- **B5's 2-minute hold runs the net in run mode at 0.9134 m** (closed loop), not hold mode.
- **C1:** between pushes, the operator's "ready" answer is the re-arm for that push. The loaded T step goes to the hip alone, raw, past the change limit.

## Observation choices

| Input | Choice | Why |
|---|---|---|
| Joint velocities | zeros, in the frame and in the history | The A2 ramp moves the residual by 0.002 against finite differences; telemetry is 20 Hz and quantised. |
| Last-action cams | the net's own clamped cam output (what the env applied) | Zero moves the output by ≤ 1.2e-5. |
| Action delay | none: the last action is the previous step's command (training's `action_history_buf[:, -1]`, the commanded and clipped action). T goes out at once. | A 1-step delay moves it by ≤ 5.7e-5. |
| History column 15 | 0 (the env's raw value on every capture row). The stand-net input writes column 15 of the current frame only. | The encoded height moves it by ≤ 1.3e-6. |
| Heights | all 108 = h − 0.3, refreshed every 5 net steps from the limiter state before the step | |
| Tile flags | (0, 1) = flat floor | Training carries both (52 % / 48 %); (1, 0) gives the same residual. |
| Body velocity, commands, facing | 0 | |
| Mass | 88.5 kg | |
| COM | 0 | |
| Friction | 1.0, overwritten by the estimator | |
| Stiffness / damping ratios | the constant row of the capture | |
| IMU | `imu_mode: zeros` by default (D3). `live` uses accel roll/pitch and gyro, with the mount axes unchecked (AUDIT 11). | |
| Net rate | 10 Hz (provisional, B3); the limiter dt is the configured period | |

## Thresholds left provisional (`runner_settings.json` → `provisional`)

| Setting | Default | Set from |
|---|---|---|
| `follower_age_s` | 150 ms | B3. FRONT gaps on 2026-11-24: p99 218 ms, max 391 ms. |
| `front_age_s` | 0.5 s | addition |
| `loop_stall_extra_s` | 100 ms over the period | |
| `net_hz` | 10 | B3 |
| `max_step_counts` | 25 counts per send | B2 / B3 |
| `stop_band_edges` | 20 | B2 |
| `wrong_way_margin_edges` | 6 | |
| `leg_spread_edges` | 60 | B5 |
| `table_hip_abort_margin` | 20 | |
| `d3_knee_range_edges` | 83 | |

Fixed by PLAN: the 0.25 deadband, pre-stall (PWM 60, 3 edges, 0.5 s), tilt 0.1 rad, 560 on the table, 337-594 on the floor, the 20-edge settled gate, D1's 12-edge sag, the 26 kg up-step stop, and the B5 inclinometer tolerances (3° left vs right, 5° vs 68°: runner values).

## Unit tests

```
cd <worktree> && CUDA_VISIBLE_DEVICES= <venv>/bin/python -m pytest -q -p no:cacheprovider -o log_cli=false tests/unit/test_stand_runner_*.py
```

They cover the history ring, the 5-step height refresh, the limiter dt, restore on f6a19e90 (RESTORE_TIMEOUT_S 5.695), the builder's columns against smoke-capture rows, the agent.yaml pin, the rsl_rl shim against the real one, the golden, the bridge against the oracle, every monitor rule, the parser and the config.

- isaac_venv: 50 passed.
- fwtest-venv: 48 passed, 2 skipped (the shim-vs-real-rsl_rl and agent.yaml content checks need rsl_rl or yaml).

## Code review (fable·high)

(filled in below)

## Open questions for Nick or the laptop

- Does the laptop's Python have torch (CPU) and pyserial? Installing torch is a download only you can approve (D5).
- Where should the recorder write on the laptop? The default is `runner_logs/` under the working directory (`--out`).
- Are the yaw motors fitted, and are the cams at home? The observation assumes both at exactly 0.
- Does opening COM6 still reset FRONT on Windows? The runner assumes it does and homes after connect either way.
- Are the IMU and the battery monitors alive after the flash? The default is IMU zeros (D3).
- D4: should the firmware get a T breakaway floor before B5 / D3 (finding 1)?
