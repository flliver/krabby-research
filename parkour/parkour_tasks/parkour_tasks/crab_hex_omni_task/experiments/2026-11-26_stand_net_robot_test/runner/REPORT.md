# Stand-net robot test: the laptop runner (A1-A3) — report

REQ run1, 2026-11-26. Branch `stand-net-robot-runner`: f6a19e90 (robot-stand-network-retrain) with fw2's 0b2ccfe4 merged (tree 5eb2fafe, as the card said). Desktop only. CPU only throughout; no Isaac, no hardware, no downloads.

**Results** (round 7, the final code: 42666201; ad7a454b after it changes only OPERATOR_SHEET and REPORT. Round 6's numbers below are kept where round 7 reran only part of a gate):
- **A2 passes in both desktop venvs.**
  - The golden reproduces: cams within 1.53e-5, hips and knees within 4.8e-6, and the deadband's zero pattern matches exactly on all 570 stand rows.
  - At pinned neutral rows, model_1500's largest hip or knee residual is 0.022, against the gate of 0.1.
- **Round 7's gate runs on 42666201: A3 immediate and batched, 55 of 55 each, with no accommodation** (416.0 / 436.3 s; true armed max 7.5 / 6.9 ms; the batched summary names the PLAN-expected ramped-target home loss). See "Round 7".
- **A3 passes 55 of 55 checks in every gate run of round 6**, with no accommodation: immediate (416.1 s), batched twice (437-438 s) and batched beside 16 busy CPU processes (449.2 s); the forced step-stall run passes 37 of 37 with only its forced T4-4 accommodation. 8 runner sessions each; loop stall at PLAN's 100 ms. The batched runs replay the laptop's read-batch gaps from a random offset per session (delivered p50 0.158-0.160 s, max 0.41-0.42 s). A3's retries now run only where the mode needs them, every retry is listed, and an abort's own H must reach the wire by its ABORT line (HOST_REVIEW_5 C1 / C2). It shows:
  - every abort rule A3 can drive fires (the few it cannot are unit-tested: see "Rules A3 does not exercise");
  - every exit the runner survives sends H, and no T goes out after an H until the operator re-arms;
  - a lost H is caught and re-sent (S2), and after that dirty watch `arm` refuses with a fresh H (M1);
  - on the floor, held at 0.80 m, no command sends a raw step (S4 / R1, C9); at the table no knee T goes out while its hip is above 560 (C1);
  - the bridge matches the oracle within 0.9 counts, and the plant at the oracle's 0.80 m counts reads the posture map back with SIDE applied;
  - every staleness rule and the post-H watch survive batched delivery with no false trip; ERR FWD aborts only while armed; no torn or lost line reaches the runner;
  - the runner's armed service-pass gaps: p50 3.5 ms, p99 4.5-5.0 ms, **true max 5.3-13.7 ms** (C3: round 5's "max" column was p99.9), under load too (torch pinned to one thread).
- **Unit tests** (6 runner files, round 7's final code): 329 pass and 1 skips in isaac_venv; 328 pass and 2 skip in fwtest-venv (round 6: 292 + 1 / 291 + 2). No test can hang: a per-test 60 s wall-clock guard (a watchdog thread, faulthandler, SIGUSR1 into the main thread; no pytest-timeout), the rig's `service()` raises after 30 s, and the scripted console's fallback answers by prompt kind and ends the test after 4.
- **The full `tests/unit` failure set equals base's** (82 cases, nothing new and nothing gone; round 7's suite: 23 failed, 7669 passed, 195 skipped, 59 errors; round 6's: 7632 passed: the pass / skip split moves between runs, the failure set does not).
- **Reviews:**
  - Round 1's fable·high review (21 issues) and the host's round-2 list (`HOST_REVIEW_1.md`) are fixed, except S9, which is open.
  - Round 2's own fable·high review found 13 issues, one a blocker; all are fixed or listed.
  - The host then found the blocking `flush()`, also fixed.
  - The host's round-3 list (`HOST_REVIEW_2.md`: M1-M3, C1-C11, the HOST-1 sheet row) is fixed; that round's fable·high review found 8 issues (2 majors), 7 fixed and 1 kept (it fails safe). See "Round 3".
  - The host's round-4 list (`HOST_REVIEW_3.md`: B1-B5, M4, S3-2…S3-10, F7) is fixed; that round's fable·high review found 2 majors, 2 mediums, 4 minors and 4 nits, all fixed. See "Round 4".
  - The host's round-5 list (`HOST_REVIEW_4.md`: B1-B3, the mutation survivors, R4-2…R4-4, T4-x, F3) is done, none skipped; this round's fable·high review found 4 mediums, 6 minors and 2 nits, and a follow-up check of the later commits 1 low-medium, 1 low and 1 nit, all fixed. See "Round 5".
  - The host's round-6 list (`HOST_REVIEW_5.md`: A1-A2, B1-B3, C1-C3, the 13 survivors, E) is done, none skipped; this round's fable·high review found 1 medium, 5 minors and 4 nits, and a follow-up check of the fix commit 5 untested fix halves and 3 lows, all fixed. See "Round 6".
  - The host's round-7 list (`HOST_REVIEW_6.md`: A, the B survivors, the C nits) is done, none skipped; the fable·high check of A and the new tests found no critical, major or medium (3 minors in code, 2 test gaps, 3 tight timing margins, nits): all fixed but one nit (S4's call site, below). 35 targeted mutants, all killed. See "Round 7".

## What was built, and where

All paths are under `experiments/2026-11-26_stand_net_robot_test/`.

| Path | What |
|---|---|
| `PLAN.md`, `AUDIT.md` | The spec, copied unchanged (first commit). |
| `runner/stand_runner.py` | The CLI the laptop runs: `--session`, `--settings`, `--port`, `--ckpt`, `--out`; and `soak --seconds 60` (round 4: the receive-only port soak, `snr/soak.py`). |
| `runner/snr/` | The runner package. Its runtime imports are torch, numpy, pyserial and this repo. It uses no POSIX-only API (msvcrt console on Windows). |
| `runner/snr/netpath.py` | The net path: sh_dagger_core / sh_core / sn_common loaded by path, after the plant variables are set with setdefault; `activate_phase` is not called. It refuses unless `H_SETTLED == 0.9134`, and forces sh_core's lazy sh_kin / q-table / R loads at start. The rsl_rl shim is installed only when rsl_rl is absent. Policy classes load through a synthetic package over `parkour/scripts/rsl_rl/modules` (as audit probe P1 did). The checkpoint sha256 is checked before `torch.load`. The forward is `stand_net_input` → `act_inference(hist_encoding=True)` → `stand_action(deadband 0.25)`. |
| `runner/snr/obs.py` | The 1149 row in the env's layout (observations.py:285-334). Every synthesised input is a `Pins` field. |
| `runner/snr/kin.py`, `bridge.py` | Counts ↔ angles through the refit-v4 maps, and action → T through `sh_kin.angles_from_action`. The finite check, envelopes and change limit live here too. |
| `runner/snr/telemetry.py`, `monitor.py` | The parser (`LEFT ;` / `RIGHT;` prefixes, raw counts, SENS, ERR, boot/role lines, IMU) and every PLAN abort rule. |
| `runner/snr/link.py`, `recorder.py`, `console.py` | The SDK with a tee on its port: every RX/TX line goes to `raw.log` with a host timestamp. Also `steps.jsonl` (obs, raw net output, routed action, T values, telemetry incl. current), `events.jsonl` (every prompt, answer, confirmation, abort and gate), and the H-key console. |
| `runner/snr/runner.py`, `steps.py` | One process, one port. The service loop, the start sequence, the shadow / hold / run modes, re-arm and re-home, and the B2-D3 step tools. |
| `runner/config/` | `agent_SH_HW1124_FT_s19.json` (from agent.yaml, sha256-pinned), `runner_settings.json` (all thresholds, with the provisional ones listed), `session_template.json` (the six B1 strokes), and `make_agent_json.py` (desktop only). |
| `runner/a2/a2_port_check.py` | A2: golden, neutral rows, sweep → `results/a2_<venv>.json`. |
| `runner/a3/` | A3: `plant.py` (the 18-joint kinematic plant), `host.py` (three-board PTY host), `drive_runner.py` (the runner as a child process), `rehearse.py` (scenarios and checks) → `results/a3_rehearsal.json`; `--batched` replays the laptop's read-batch gaps (`batch_gaps_run4.json`, a random offset per session) → `results/a3_rehearsal_batched[_load<N>][_<tag>].json` (round 6: `_run1`, `_run2`, `_load16`, `_forcedstall_main`; round 7: `_r7`); `--load N` runs N busy CPU processes beside it. |
| `runner/OPERATOR_SHEET.md` | The one page for A4. |
| `runner/HOST_REVIEW_1.md` … `_3.md` | The host's fix lists for rounds 2-4, committed as received. |
| `runner/probe_refs/` | The audit's probe scripts, copied for reference (their paths still point at the audit tree). |
| `tests/unit/test_stand_runner_{obs,net,bridge,monitor,runtime}.py` | Unit tests. |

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

  The last-action, action-delay and column-15 choices change the row but move the net output by at most 6e-5: the stand mask covers the last action everywhere except the estimator's input (columns 65-74). **Joint velocity by finite differences is different:** on the ramp it moves the raw output μ by up to 0.0144 and the executed stand action by up to 0.0063 (the host's measurement). Zeros stay the choice.

## A3: firmware-in-loop rehearsal (fwtest-venv)

Command: `CUDA_VISIBLE_DEVICES= fwtest-venv/bin/python runner/a3/rehearse.py --out <dir> [--batched] [--load N] [--tag T] [--force-step-stall]`. Round 7's gate runs (see "Round 7"): immediate (`results/a3_rehearsal.json`, now round 7's) and batched (`a3_rehearsal_batched_r7.json`), 55 of 55 each, no accommodations. Round 6's gate runs (see "Round 6"): immediate 416.1 s (`results/a3_rehearsal.json`), batched ×2 (`a3_rehearsal_batched_run{1,2}.json`) and batched under load (`a3_rehearsal_batched_load16.json`), 8 runner sessions each, 55 of 55 checks in all four, no accommodations; `--force-step-stall` (`a3_rehearsal_batched_forcedstall_main.json`, 37 of 37) forces the T4-4 branch. The summary line also prints the accommodations (anything the harness did to get past a runner abort), the service-pass gap distribution and the S4 ramp's residual. The table below is from round 4's runs except where a row says otherwise.

**Batched delivery (round 4, B5).** The host holds the runner-bound lines and releases them at the laptop's measured read-batch gaps: run 4 of 2026-11-30 (`a3/batch_gaps_run4.json`, 7375 gaps, p50 156 ms, max 344 ms, replayed in order) with the 11-29 max of 410 ms spliced in every 300th batch. The runner's writes reach the firmware at once. A PTY write takes at most ~9.7 kB, so the host keeps the unwritten remainder; every session checks its runner's `raw.log` for torn or fused lines (0 in both modes).

**Setup.**
- The copied `libkrabby_host.so` (from jolly-boyd at 0b2ccfe4, sha256 e0a3e83a…) runs the hallcal-1125 sketch on three boards. The host rebuilt it offline from this branch and got the same bytes.
- Each session runs B1's full C on the plant first; its `KNEE … travel=` lines (FL 765, FR 785, RL 790, ML 801, RR 780, MR 770 in the main session) become the session strokes.
- The runner runs as a child process on the PTY (the line console), answered through stdin, with the hold-key self-test answered by a line `h`.
- C SEEK runs at 4× real time, everything else at 1×. D2 is shortened to 3 s + 4 s in A3.

**Gate results** (from the final JSON):

| Check | Result |
|---|---|
| Bridge round trip vs the oracle (firmware target − oracle, through the firmware's own T arithmetic) | **0.80 m:** hips −0.9, knees +0.5. **0.9134 m:** hips −0.5, knees +0.5. All within ±2. The plant settled 18.6-19.3 edges from target (the stop band). |
| Plant at the oracle's 0.80 m counts → observation | Hips −0.1998 (want −0.1993). Knees +0.1805, −0.1802, +0.1805, −0.1829, +0.1829, −0.1828 (want ±0.181, signs = SIDE). |
| Version line, stroke check at Neutral, homes recovered (all nonzero) | pass |
| Boot banner + ROLE_HINT injected before C SEEK | ignored (the boot rule is armed only after C SEEK) |
| Shadow sends no T; hold re-sends one fixed set | pass; 30 T in 3 s at 10 Hz |
| Operator H in run mode | H on the wire after 9 ms; 0 T until re-arm |
| ERR line / boot banner / ROLE line / SENS E→x / NaN position | abort, H on the wire after 15-43 ms, 0 T after |
| LEFT telemetry silenced | `telemetry_age` after 4 FRONT frames without LEFT (~204 ms of board time): H 0.20 s after the cut immediate, 0.34 s batched |
| **B4:** `ERR FWD RIGHT: line overflow` while armed / `ERR FWD LEFT` at the menu, disarmed / `ERR FWD RIGHT` mid C SEEK | armed: `err_fwd_armed` abort, H on the wire; disarmed: logged and counted, no H; mid C SEEK: no H, C SEEK completed. Both modes |
| Runner process stopped for 0.35 s (SIGSTOP) | `loop_stall` 352 ms on resume |
| Hip driven backwards, from the 0.80 m posture back up to Neutral | `wrong_way`: error 144 > planned 118 + 20 + 6 (from Neutral downward the hip passes 560 within ~26 counts, where C1's backstop and wrong-way race) |
| **C1:** FLHL put at 570 while disarmed; `neutral`, `fixed 1`, `run 1` | all 3 refused ("hip measured above 560"); 0 T |
| Hip teleported to 595 on the table | `envelope` (with `wrong_way`) |
| Blocked hip, **step** target (B2's 120-edge step) | `pre_stall` at 0.71 s; no ERR STALL followed and SENS stayed E (home kept) |
| Blocked hip, **ramped** target | `pre_stall` came first, not ERR STALL (finding 3). **Batched (round 4): the runner's pre-stall H still came first, but the firmware's own 1 s ERR STALL also fired before the H took effect and cleared FLHL's home; `arm` then refused (SENS x) and the harness re-homed.** This is the host's timing F3 (pre-stall vs the loaded ramp, deferred to fw3 and D4) |
| **S2:** the host dropped every H line for 0.3 s mid-ramp | 4 H lines dropped; STILL DRIVEN printed, H re-sent; every joint undriven at the end |
| C1 timed jogs | J at 80 / 100 / 128 / 150, H after 0.50 s each; every push applied and judged on its last 5 driven frames; no abort; the loaded T step (64 edges) broke away at PWM −60 (immediate) / −58 (batched) |
| Tilt at the parser (floor, live IMU) | `tilt` roll 0.150 |
| Floor, one hip at 15 % speed on the ramp | the residual rule fired first (0.266) |
| **S4 / R1 (C9):** floor `run 30 0.80`, operator H there (hips at 415: 0.80 m's 396.9 + the stop band), then `d1`, `neutral`, `fixed 1`, `run 5`, `run 5 0.85` | all 5 refused; 0 T |
| Commanded hip below the floor band (`run 30 0.62`) | `bridge` abort at 334.6 |
| `seek` in the floor stage | the stage drops to table; C SEEK and Neutral complete with no abort |
| Leg spread (threshold 30, one hip at 40 % speed) | `leg_spread` 31 > 30 |
| Floor residual (`floor_residual_trigger` 0.015, the deadband kept at 0.25) | abort on the first net step; 0 T sent |
| **M1:** `arm` after S2's dirty watch, y to every question | STOP AND ASK: a fresh H, a new watch, no arm, 0 T; after the new watch ended clean, `arm` worked |
| Exits: `quit`, SIGTERM, SIGINT, an unhandled exception | H on each (3-4 H lines: quit's own H first, then close's three) |
| SIGKILL mid-move | no H; FLHL went from 485 to 438 against its last target of 419 (19 short = the stop band): the last T stays in force |
| Knees with a 75-PWM breakaway on the ramp | all six knees ERR STALL at 1.63 s; the runner aborts on the ERR line |
| **N2:** `seek` after that real stall (knee homes lost, SENS x) | all six knees back to SENS E |

**Service-loop gaps**, recorded by the runner itself (gaps over 30 ms while armed): none in either round-4 mode, apart from the deliberate 0.35 s SIGSTOP. 0 recorder rows dropped.
- An earlier run aborted on a 102 ms gap, under PLAN's absolute 100 ms rule. The host traced it to the runner's own `ser.flush()`: on Linux that is tcdrain, which on the PTY waits until the host has read the line.
- On Windows it would be worse: pyserial 3.5's `serialwin32.flush()` is a 50 ms polling loop, run after every SDK send.
- The tee's `flush()` is now a no-op, and the real flush runs only in `Link.close()` after the final H. The test is `test_send_t_and_send_h_return_fast_through_the_real_sdk`.
- A3 keeps PLAN's 100 ms with no override.

**What A3 cannot show.**
- **Not covered by A3, unit-tested instead:** the drain before the port closes (the PTY keeps the bytes), the post-H watch's 150 ms grace, post-H questions answered no (A3 answers every question y), and a Ctrl-C mid-write (A3 signals only at the idle menu). See "Rules A3 does not exercise".
- **Timing only as modelled:** sim time runs 1× here (4× during C), with no baud limit and no Windows scheduler. The batched mode replays the laptop's measured read-batch gaps, but not Windows' 15.6 ms clock tick or the runner's own reader on the laptop (the A4 soak measures that).
- **No force and no load.**
- **The plant's motion is a model:** a 60-PWM breakaway and 2× the measured unloaded hip speed.
- A hard kill leaving the last T in force is the firmware's behaviour; A3 shows it, it does not fix it.
- **The host sim shares one digital/PWM pin record across the three boards.** So the telemetry EN fields are shared-pin values. The plant reads a joint's PWM with `three_board_actuator_command_pwm`, falling back to that joint's last telemetry PWM (≤ 60 ms old) when the shared EN pin reads LOW; that happened on 807 joint-ticks in the main session. This is a sim limitation, not the robot's.

## Findings for Nick (from A2 / A3)

1. **A joint at rest 20-59 edges off its target never moves.**
   - The T loop gives it PWM = error, below a ~60-80 breakaway, and the firmware quiet-stops it after 3 s with no ERR line.
   - In A3 a hip resting 24 edges short of Neutral stayed there, so the runner's Neutral check stopped and asked.
   - This is decision D4's "breakaway PWM floor for T". It bears on B2's reliable step, the B5 / D3 settled gates, and every small correction.
2. **On the 0.08 m/s ramp a knee with a 75-PWM breakaway stalls before it moves**, and all six did in A3. With 60 it just breaks free. AUDIT 10 predicted this; B5 measures it.
3. **On a ramped target, the runner's pre-stall H beat the firmware's ERR STALL in sim**, so the home was kept, against PLAN's expectation. The margin is about 0.1 s, so it is timing-dependent. On the robot, assume the firmware may still trip first.
4. **On the floor, an ~80-edge lag on one hip pushes the net's residual to 0.25.** The residual abort then fires before a 60-edge leg-spread rule. The leg-spread threshold matters only below that lag.
5. **The hips lag the height command by about a second** (breakaway, then Kp = 1 PWM per edge). The leg-spread rule therefore watches until every hip has stopped driving, not only while the target moves.
6. **Lag drives the residual (R9, the host's measurement).** A uniform 1 s lag on the down-ramp gives a residual of about 0.23, and 1.5 s exits the deadband. Expect floor residual aborts on loaded down-steps. Read B5's ramp maximum against about 0.15, not only its exits, and consider slower D3 ramps.

7. **Under the laptop's batching the plain 0.9134 → 0.80 m floor ramp nears or trips the 0.25 floor residual limit (round 5).** The observation is up to ~0.4 s stale (T4-7) while the hips wait out their breakaway, and the net answers the apparent lag with residual: the S4 ramp's FLHL residual peaked at 0.143 immediate, 0.18-0.27 batched (the host's three reruns aborted at 0.253-0.265; the reviewer's run reached 0.231). On the robot expect intermittent residual aborts on a floor `run … 0.80` and on D3's down-steps; B5's ramp maximum and D2's observation age are the measurements. Before D3: Nick's call on the limit, the ramp rate or the step size.

## Deviations from PLAN or the brief, and why

- **Cams and hip-yaws interleave, against the brief's table.** The brief lists cams at 17-22 and hip-yaws at 23-28. In the env's joint order they interleave: hip-yaw at 17+2i, cam at 18+2i. The smoke-capture rows confirm it, and so do sh_dagger_core's `CAM_COLS`. Both are exactly 0 here, so no value changes.
- **Neutral = the posture map at 0.9134 m through the bridge:** hips T 0.500, knees 1 − 389.5/S (0.491-0.514). It is not the SDK's flat 0.5, so the net starts at its own neutral.
- **Added triggers, both marked provisional:**
  - FRONT telemetry age (default 0.5 s, above the 391 ms maximum in the traces);
  - UNKWN-role telemetry, as a role line.
- **The loop-stall rule:** a gap between service passes above PLAN's 100 ms, absolute; the passes run every few ms. Tick lateness above period + 100 ms, relative to the net period (AUDIT 5).
- **Table envelope (AUDIT 15):** a commanded hip above 560 is **clamped** to 560 and logged. A measured hip above 560 + 20 is an **abort**. On the floor, a commanded or measured hip outside 337-594 is an abort. **There is no knee envelope**; D6 sets none.
- **The version check takes per-board expected strings.** The host build answers `dev-local|-|-`, because the sim's followers never answer V. The robot default is hallcal-1125 / 6cb51640 on all three boards.
- **Neutral also stops and asks if any joint settles outside the stop band.** This is a runner addition. It is what finding 1 tripped.
- **"Settled rows" count only telemetry frames from after the command.** A3 caught Neutral passing on stale frames from before the T went out.
- **B5's 2-minute hold runs the net in run mode at 0.9134 m** (closed loop), not hold mode.
- **C1:** between pushes, the operator's "ready" answer is the re-arm for that push. The loaded T step goes to the hip alone, raw, past the change limit.
- **The hold key.** On the laptop console **Esc** is Hold All, always. `h` is too, except while the typed buffer starts with `b2` (the only command that takes joint names), and always while the runner drives with no prompt waiting. The partial buffer is cleared at every prompt and every hold.
  - No command contains an h: `seek` (re-home), `observe` (shadow mode), `fixed` (hold mode), `?` (help). The aliases `home`, `hold`, `help`, `rehome` and `shadow` are gone.
  - On Windows the runner refuses a stdin that is not a real console, unless `--line-console` is given. The line console takes a line with Esc or made only of h, then Enter.
  - Every start runs a hold-key self-test before C SEEK, and `seek` runs it when it has not passed. `arm` is refused until it has.
- **Input typed before a question is shown is discarded**, so no typed-ahead `y` answers the next question unread. An Esc or h in it still holds.
- **`seek` sets the stage to `table`**, since the table is at 34 in and the feet hang clear; the floor needs `stage floor` and D1 again. **D2 needs D1, and D3 needs D2, passed in this runner process** since the last re-home or floor H; the session file alone does not count. D3 asks if B5 is not marked complete.
- **Any H on the floor clears those in-process passes** (the body is back on the table).
- **A refused precondition sends nothing**, not even H: `Refused` for a wrong stage, a missing pass or joints not ready. A gate failure is a stop-and-ask, and sends H.
- **An unexpected exception inside a menu command sends H and keeps the session connected** (AUDIT 7); only `quit`, a signal or Ctrl-C end the process (H first).
- **Every runner timer is monotonic.** `raw.log` carries wall and monotonic time.
- **D3 checks C1's PWM-128 force before any step.** It uses the scale reading as read (PLAN: about 26 kg on the scale), not the reading minus the pre-push value. A push counts only if its telemetry showed the jog (EN 1, |PWM| ≥ 0.9 × the command); each push stores the scale reading from before it.
- **Hold All goes out as `\nH\n`, three times 50 ms apart, and is verified.** The leading newline ends a half-read line, and an empty line is a no-op in the firmware. H #2 and #3 go out inline, before anything unwinds (round 4, C2 / S3-3), and every H goes straight to the port, its log row written on the next service pass, so a slow disk never spaces them out. A post-H watch then reads every hip and knee frame for about 1 s.
  - **"After H" is judged in the stream, not on the host clock (round 4, B2; rewritten round 5, T4-9 and B3).** On the laptop a read batch holds frames up to ~0.41 s old, so a frame received 150 ms after the H may still predate it. The first batch after the H is every line received within `post_h_first_batch_s` (60 ms, a fixed window, never chained) of the first line received strictly after the H write; where the port reports its input backlog (`in_waiting`, read after every line), the first batch also runs until the first line after the write that left the backlog empty (round 5, B3: a slow reader or a held lock can stretch one read-out's stamps past 60 ms, but every line before that drain was already in the driver). A joint's post-H frames are its frames after that, minus its first `post_h_skip_frames` (2: one board frame plus FRONT's relay). The round-4 rule that chained lines received within 20 ms of each other into batches is gone: an undelayed stream (a line every ~17 ms) chained into one endless batch and no watch ever verified.
  - **What a clean watch shows (T4-2).** A clean watch shows the joints undriven after the first batch; it does not show that the H arrived. On the laptop the watch is blind for about 0.5 s after the H (the first read batch, up to ~0.41 s old, plus the skipped frames): a joint that keeps driving for less than that and then reaches its T target by itself ends in a clean watch while still holding an active target (pushed by hand, it drives back). Only a positive H acknowledgement from fw3 (a per-board line on H, or a target bit in telemetry) can close this; until then the power cut is the backstop at every hands-on step.
  - Two post-H frames that show EN 1 or PWM ≠ 0 re-send H, plus `J<joint> 0` for a jogged joint, and print `STILL DRIVEN - CUT POWER`. No post-H frame at all is "H not verified".
  - "Driven" needs the joint's last two post-H frames to agree (C11): one corrupted frame never prints STILL DRIVEN. A joint whose last post-H frame is driven at the watch's end gets one more H (and `J<joint> 0`) and one extension (S3-5); the watch can't end clean on it. A dirty watch's jogged joints carry into the next watch.
  - The next C1 push, a jog-back, `arm`, C SEEK, B5's hands-on prompt and the end of C1's loaded step all wait for the watch, and none goes on when it was not clean.
  - **`arm` has no override (M1, round 3).** While a watch runs it is refused. After a dirty or unverified watch it sends a fresh H, starts a new watch and stops; only a later clean watch lets `arm` ask its question. If telemetry never returns, the runner cannot arm: `seek` or a restart.
  - A clean watch means "not driven", not "the H took effect": it cannot show H on a joint that was already at rest.
  - C SEEK waits because the watch's own repeats would abort a calibration.
- **Every path that arms the link goes through one helper (`_arm_link`, C4).** It refuses while the recorder cannot write and while the last post-H watch is running or was not clean.
- **Every command reaches the port through one of two link helpers (C6).** `_send_motion` (T, J, C) checks the armed latch inside the link lock, so an H from the console-close thread can't land between the check and the write. `_write_stop` (H, `J<joint> 0`, V) is allowed while disarmed. fw3's keep-alive can go in one place. Two writes bypass the helpers (S3-10): the emergency H (`Link.emergency_h`, signal handlers and the console-close thread) and the SDK's own H inside `connect()`.
- **At table stage, no knee T while that leg's measured hip is above 560, or has no fresh position (C1, the HOST-1 analogue; round 4's S3-2 makes a missing, NaN or stale hip count as out).** `neutral`, `fixed`, `run`, `b2`, `b3`, `b5` and C1's pose refuse up front, with nothing sent, and point to `seek`'s supervised jog-back (hips first). As a backstop, a knee T in any later send aborts with H. The floor stage is unchanged this round (PLAN D6's band reaches 594; fw3 decides the firmware's own rule).
- **On the floor, no command sends a raw step under the body (S4 / R1).**
  - `d1`, `neutral`, `fixed`, `d3` and `run` are refused (nothing sent) unless every hip and knee is within the stop band of the posture they start from. The message names the route: table to 34 in, then `seek` or `stage table` → `neutral` → `stage floor` → `d1`.
  - Floor holds go through the bridge (change limit from the measured positions, floor envelope).
  - A floor `run` needs D1 in this process; any height change also needs D2 and C1's force check, as D3 does.
- **Any stage change asks its question** ("body carried by the table at 34 in, feet clear?" for table), then sends H and disarms.
- **`arm` is refused unless this process** passed the boards check, the version check, the hold-key self-test and C SEEK, and while the recorder cannot write.
- **Logging can never block H.** The tee writes the port first. The recorder never raises: a failed write sets a flag, and the service loop turns that into a stop-and-ask.
- **On Ctrl-C, Ctrl-Break and SIGTERM**, the signal handler sends H itself before anything unwinds. `shutdown` ignores a second Ctrl-C. On Windows a best-effort console-close handler writes H; it is untested.
  - **Round 2's claim that this "can't deadlock" was wrong (M2).** The handler's H went through the tee into the recorder, whose plain lock the interrupted frame could hold, and the process hung after one H.
  - Now the emergency H (`Link.emergency_h`) writes straight to the underlying port and never touches the recorder. It takes the link lock with a 0.2 s timeout, writes anyway after that, and is recorded afterwards.
  - Every recorder acquire is timed (50 ms). A row that times out is dropped and counted, shown in `status` and the exit event. fsync runs outside the lock, and no H path fsyncs (C2).
  - The tests raise a real SIGINT, with the production RLock, while the recorder lock is held and during `send_t`. Each leaves H on the wire within 1 s, and a SIGALRM turns any block into a failure. **These tests are POSIX-only** (S3-7): Windows has no SIGALRM and delivers Ctrl-C on its own thread. pyserial's `serialwin32` also shares one OVERLAPPED structure between writes, so a second thread's write (the console-close H) during a main-thread write is untested on the laptop.
- **`quit` sends H before the session save (C7).** Ctrl-C read as a console key holds, then interrupts.
- **The recorder refuses an `out_dir` that is a network path, a non-fixed drive, or a sync-client folder (C7).** The drive-type test is Windows only; elsewhere only the sync-folder rule applies.
- **The console re-prints the question and the pending buffer after any message (C8).**
- **Settings are range-checked at start** (`Settings.problems`); the runner refuses to start outside the ranges. `send_jog` caps |PWM| at 150.
  - Round 3 (C5) adds: PLAN D6's floor band (inside 337-594), `target_still_s`, the D2 durations (PLAN's 5 + 10 min), B3/B4/B5 durations, the B5 knee tolerances, non-empty version and commit strings, and A2's observation choices (`joint_vel` zero, `last_action_cams` net, `action_delay` 0, tile flags (0, 1)).
  - A3's 3 s + 4 s D2 is allowed only through the harness's `rehearsal=True`, a Runner argument that the laptop's `stand_runner.py` never passes and no settings file can set.
- **Telemetry staleness is counted in board time (round 4, B1).** The laptop's reads arrive in batches (11-30: median 0.156 s apart, max 0.36-0.41 s), and every round-3 host-time limit false-tripped under them: follower age at 150 ms fired 175-192 times per armed minute, and even at the 0.3 s cap 33-41 times.
  - A follower is stale after more than `follower_stale_frames` (3) FRONT frames without one of its lines. FRONT relays about one line per follower per FRONT frame (19.5 a second).
  - A hip or knee is stale after more than `joint_stale_lines` (3) of its own board's lines without its segment (C11).
  - A board silent for `link_silence_s` (0.6 s) of host time is a dead link (FRONT silent leaves no frames to count). That limit sits above the measured batch max and below fw3's planned ~0.75-1 s watchdog.
  - Replaying the laptop's four 11-30 logs (65 armed minutes, incl. boots, C runs and loaded stands) through the new monitor gives 0 staleness trips. The only armed trips are its 3 `ERR FWD` lines, which abort while armed by B4's policy.
  - The jump filter is still open.
- **`ERR FWD LEFT|RIGHT: line overflow` is one relay-lost follower line (round 4, B4; the host's policy, Nick may overrule).** It is logged and counted (`status`, the exit event and line). While disarmed or during C SEEK it sends no H and clears no floor pass; while armed it aborts (`err_fwd_armed`: the lost line might have been an ERR STALL). Every other ERR line still aborts in every state; this changes PLAN's "any ERR line aborts".
- **The session file is written by a writer thread (S3-3)**: snapshot in the main thread, temp file plus `os.replace` off it, joined at exit. A slow disk never blocks the loop, armed or not, and the session file's folder gets `out_dir`'s check at start.
- **`raw.log` rows are queued and written by the recorder's own thread (round 5, B3).** The SDK's reader thread used to take the recorder lock for every RX row and could wait up to 50 ms while an H path flushed, stamping a whole batch late. Now no caller takes the lock for a raw row; the rows reach the file in recording order every ~20 ms, and `flush` / `close` drain the queue. The cost: **a hard kill (SIGKILL, power loss of the laptop) can lose the last ~20 ms of rows** (before, each row reached the OS as written). Past 200000 queued rows (a disk stalled for many seconds) rows are dropped and counted.
- **The post-H first batch also waits for the port's backlog to drain (round 5, B3)**, where pyserial reports `in_waiting`; a reader that never drains leaves every watch unverified (fail-safe, said on the console). The A4 soak measures how often that happens on the laptop.
- **`deadband` must be 0.25**, the trained value. The floor residual abort has its own `floor_residual_trigger`, ≤ the deadband (N4).
- **Start-time numeric self-check of the net path (N5):** the bridge's counts at 0.80 m within 0.5 of 396.9 / 306.5, and the Neutral residual 0.0198 ± 0.002, or the runner refuses to start. The start event records git HEAD.
- **D3's step heights are spaced by knee c** (R8), so no knee step is shorter than B2's reliable step.
- **The re-home jog-back offer** comes for a hip estimated above 540 counts (a 20-count margin under Curl only's 560). When the homes may be stale (any boot line or SENS change since the last C SEEK) it asks about every hip, by eye, and each yes jogs 1 s with no position stop.

## Observation choices

| Input | Choice | Why |
|---|---|---|
| Joint velocities | zeros, in the frame and in the history | The A2 ramp moves the residual by 0.002 against finite differences; telemetry is 20 Hz and quantised. |
| Last-action cams | the net's own clamped cam output (what the env applied) | Zero moves the output by ≤ 1.2e-5. |
| Action delay | none: the last action is the previous step's command (training's `action_history_buf[:, -1]`, the commanded and clipped action). T goes out at once. | A 1-step delay moves it by ≤ 5.7e-5. |
| History column 15 | 0 (the env's raw value on every capture row). The stand-net input writes column 15 of the current frame only. | The encoded height moves it by ≤ 1.3e-6. |
| History columns 6-7 | pushed as they are (the omni term has `ZERO_STEERING_HISTORY = False`; round 1 zeroed them). 0 at the pinned values, so no effect. | N1 |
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
| `follower_stale_frames` | 3 FRONT frames (a follower stale at the 4th, ~205 ms of board time; PLAN's 150 ms is ~3) | the A4 soak / B3. On 11-30 a follower line came every FRONT frame, 2-3 only around an ERR FWD loss |
| `joint_stale_lines` | 3 of the board's lines | the A4 soak / B3 (C11, addition) |
| `link_silence_s` | 0.6 s of host time (range 0.45-0.7) | the A4 soak: above the batch max (11-30 max 0.41 s), below fw3's ~0.75-1 s watchdog (addition) |
| `post_h_skip_frames` | 2 per joint, after the first read batch past the H | runner choice: one board frame plus FRONT's relay (a receive-only soak cannot measure it) |
| `loop_stall_extra_s` | 100 ms, absolute (PLAN), between service passes; tick lateness uses period + 100 ms | B3 |
| `net_hz` | 10 | B3 |
| `max_step_counts` | 25 counts per send | B2 / B3 |
| `stop_band_edges` | 20 | B2 |
| `wrong_way_margin_edges` | 6 | |
| `leg_spread_edges` | 60 | B5 |
| `table_hip_abort_margin` | 20 | |
| `d3_knee_range_edges` | 83 | |

Fixed by PLAN: the 0.25 deadband, pre-stall (PWM 60, 3 edges, 0.5 s), tilt 0.1 rad, 560 on the table, 337-594 on the floor, the 20-edge settled gate, D1's 12-edge sag, the 26 kg up-step stop, and the B5 inclinometer tolerances (round 4, F7: each reading within 2° of its knee's angle at the measured c at the H, and within 5° of 68°; runner values). Retired in round 4, and refused at start if a settings file still sets them: `follower_age_s`, `front_age_s`, `c1_still_s` (now `c1_still_frames` 5) and `b5_knee_lr_tol_deg`.

## Unit tests

```
cd <worktree> && CUDA_VISIBLE_DEVICES= <venv>/bin/python -m pytest -q -p no:cacheprovider -o log_cli=false tests/unit/test_stand_runner_*.py
```

Six files:
- `obs`, `net`, `bridge`, `monitor`: the history ring, the 5-step height refresh, the limiter dt, restore on f6a19e90, the builder's columns against smoke-capture rows, the agent.yaml pin, the rsl_rl shim, the golden, the bridge against the oracle, every monitor rule, the parser, the config.
- `runtime`: the Runner and the menu on a fake link.
- `safety` (round 2): the real `Link` over a fake port, so the tests read the wire.
  - The H latch: after each of five H paths, the T paths `run`, `fixed`, `neutral`, `b2`, `d1`, `d2`, `d3`, floor `run` with a height, HoldTicker and `send_t` put no T on the wire until re-arm. The floor paths have their pass gates satisfied, so the latch is what stops them.
  - One test for each of the host's 18 surviving mutants.
  - Tests that pin the round's fixes: the post-H watch (re-send, jog stop, unverified, never-ending) and its gates on arm / C1 / jog-back / C SEEK, logging that cannot block H, the floor refusals and run gates, the floor HoldTicker's change limit, D1's tracking check, C1 push validity, the console buffer, the self-test in start and seek, emergency H and the ignored second Ctrl-C, settings and self-check refusal at start, stale-home jog-back questions, D3 knee-c spacing, the floor residual trigger.
  - Spot check: deleting `self.armed = False` in `Link.send_h` (the host's M35) fails 7 tests.
  - Round 3 adds the tests in "Round 3": M1, M2 (real SIGINT), N16, N03, N08, the R2 preconditions, M30, C1-C8, C11 and the review's findings. Re-applying the host's mutant strings (M16, M30, M35, N03, N08, N09, N10, N11, N16) and 4 of this round's (M1, M2, C6, C11) to the code: every one is killed, the slowest in 47 s, none hangs.
  - Round 4 adds the tests in "Round 4" (B1-B4, M4, S3-x, F7, the review) and the guards that make a hang a failure. Test feeders stamp each line of a batch separately, as the real reader does.

  - Round 5 adds the tests in "Round 5" (B2, B3's reader path and backlog rule, N19, N26-N28, N30 / N31, N33, N34, F2, R4-2…R4-4, T4-7, the soak's read-out spans, the review's M1-M3 and minors, the torch thread pin).
  - Round 6 adds the tests in "Round 6" (A1's force gate sequences, A2's drain cap, B1-B3's soak and read-out readings, C3's true max, the 13 survivors M04-M08, M14, M16, M19, M22, M33, M34, M36-M38, E's aged partial and truncated window).
  - Round 7 adds the tests in "Round 7" (A's durable mark, the B survivors, the C nits, the check's findings).

Results (round 7's final code):
- isaac_venv: 329 passed, 1 skipped (the real-SDK flush test needs pyserial, which isaac_venv lacks).
- fwtest-venv: 328 passed, 2 skipped (the shim-vs-real-rsl_rl and agent.yaml content checks need rsl_rl or yaml).

**Full `tests/unit`** in isaac_venv (host gate 2: PYTHONPATH = the worktree's `parkour/parkour_tasks:parkour:.`, `--continue-on-collection-errors`, `-m "not jetson and not isaacsim and not socketcan"`): 23 failed, 7669 passed, 195 skipped, 59 errors (round 7's final code, 813 s; round 6: 7632 passed; round 5: 7578 passed, 202 skipped; cbeda0be: 7584 passed, 195 skipped; round 4: 7553 passed; round 3: 7494 passed, 202 skipped). The failure set **equals base's** (`unit_wt_base.xml`, 82 cases), with nothing new and nothing gone.
- G1 (the `snr/__init__.py` marker) and G2 (process-wide grad mode) are fixed.
- A first run showed 7 extra failures, all "writes no bytecode" checks. They came from a stray `sh_core.cpython-312.pyc` left by one of my early ad-hoc probes. After I removed it, the run matched base.

## Code review (fable·high)

One unanchored reviewer (Fable 5.2, high effort) read the code against PLAN's A1-A3 and Abort rules; it was given no conclusions. It returned 21 findings.

| # | Sev | Finding (short) | Status |
|---|---|---|---|
| 1 | blocker | menu `neutral` re-armed and sent targets with no arm prompt, SENS check or floor table question | **fixed**: it goes through `arm()`; only the start / re-home path (after "Send Neutral now?") skips it. Tests `test_menu_neutral_*`. |
| 2 | blocker | Windows console: every h keystroke was Hold All, so `home`, `hold`, `help` and `b2 <hip>` could not be typed | **fixed**: Esc, or h as the first key of a line; commands renamed. `test_windows_console_hold_keys` |
| 3 | major | `rehome` in the floor stage aborted at once (floor envelope on curled hips) | **fixed**: the stage drops to table for the re-home. A3 `rehome_from_floor_stage` |
| 4 | major | typed-ahead input answered the next question | **fixed**: input is drained before every prompt. `test_typed_ahead_input_*` |
| 5 | major | D2 / D3 passed on stale session-file results; a missing B5 passed silently | **fixed**: in-process passes; B5 `complete` flag and incremental exits. `test_d2_and_d3_refuse_*` |
| 6 | major | safety timers on the wall clock | **fixed**: monotonic throughout |
| 7 | major | B5 settled gate read one net row; hold / dwell exits uncounted; missing row passed | **fixed**: a window of rows (the 2-min hold, each dwell + 1 s after settling); no rows = fail |
| 8 | major | B2 could not get past a joint that would not break away, and stored nothing | **fixed**: the aborted step is recorded, the summary runs, `b2 <joint> <step>` resumes |
| 9 | major | B2's stop band included steps where the joint never moved | **fixed**: only legs that moved ≥ half the step; the rest are listed |
| 10 | major | exceptions in a menu command ended the session, or were swallowed without H | **fixed**: `BadArgs` sends nothing; any other exception sends H and keeps the session. `test_internal_error_*`, `test_bad_arguments_*` |
| 11 | minor | D3's force check came only after the down-steps; scale delta vs reading; c1 re-run kept old pushes | **fixed**: checked first, on the reading; a re-run replaces that leg's pushes |
| 12 | minor | B3: an age abort gave no gap distribution; the 30-edge latency probe gets PWM 30 and never moves | **fixed**: gaps kept on abort; probe 80 edges. The 150 ms trigger stays armed in B3 as the brief says (an age abort is the B3 fail) |
| 13 | minor | tilt rule used invalid samples and went silent if the IMU dropped | **fixed**: `imu_lost` trigger (floor, live IMU) on a missing, invalid or stale (> 0.5 s) sample |
| 14 | minor | stop-and-ask inconsistent about H | **fixed**: preconditions are `Refused` (no H); gate fails send H |
| 15 | minor | C SEEK knew only DONE / FAIL | **fixed**: the SDK's `cal_robot_finished`; any non-DONE end is a stop-and-ask |
| 16 | minor | Windows: H echo printed before returning; QuickEdit can freeze the loop | **fixed / partly**: no echo; QuickEdit switched off with `SetConsoleMode` (best effort, **untested on Windows**) |
| 17 | minor | C1 loaded step took `raw0` before the prompt | **fixed**: read after it |
| 18 | minor | a stopped start (version / boards) could be bypassed with `home` | **fixed**: `rehome` runs the board and version checks first unless they passed |
| 19 | minor | the jog-back decision used homes from the last C SEEK (stale after a board reset) | **mitigated**: the estimate is shown as unreliable and the operator decides by eye. **Open:** the jog runs with the monitor disarmed (timeout 6 s, a progress check, operator hand on the power cut). |
| 20 | minor | test gaps: `loop_tick` unused, no Runner / console tests, a weak builder test, loose A3 matches | **fixed / partly**: the runner now uses `monitor.loop_tick`; 9 runtime tests added. **Open:** the builder test still copies the non-joint columns from the capture rows, so it checks column placement and the kinematics round trip, not the pinned values. The A3 informational checks (`floor_lagging_hip_aborts`, `ramped_blocked_joint_aborts`) still pass on any abort; their first rule is recorded in the results. |
| 21 | minor | no warm-up forward before arming | **fixed**: 3 forwards at start, with a warning if > half the period |

The reviewer also confirmed correct, from reading:
- joint order, SIDE, per-knee S, T arithmetic, rounding and both finite checks;
- the 1149 row against observations.py, including the mask, the estimator columns and history;
- the limiter dt;
- that every exit the process survives sends H;
- that nothing POSIX-only is in the runner path.

It did not check real Windows behaviour (msvcrt, COM6, QuickEdit, timer resolution).

Round 2 superseded parts of this table: the hold-key rule in #2 (now Esc, or h except after `b2`; commands `seek`, `observe`, `fixed`, `?`), the `rehome` name in #3, and the loop-stall rule. See "Deviations" and "Round 2".

## Round 2: the host's review of 0130a4b9 (`runner/HOST_REVIEW_1.md`)

| Item | Status |
|---|---|
| G1 package marker / G2 grad mode | fixed; full-suite failure set = base |
| S1 logging blocks H | fixed (port first, recorder never raises → stop-and-ask, arm refused); tests |
| S2 H never verified | fixed (`\nH\n` ×3, post-H watch, `J<joint> 0`, STILL DRIVEN, gates); tests + A3 `s2_lost_h_is_caught_and_resent` |
| S3 Windows h dies with a buffer | fixed (cleared per prompt / hold; h always Hold except after `b2`; no command contains h); tests |
| S4 / R1 raw floor step | fixed (refusals, floor holds through the bridge, run gates, D1 tracking check, d3 at-Neutral check); tests + A3 `s4_floor_raw_step_refused_after_floor_h` |
| S5 C1 push not applied | fixed (telemetry must show the jog; scale before each push); test |
| S6 silent line console | fixed (refuse on Windows without `--line-console`; console printed; hold-key self-test before C SEEK and in `seek`; Esc / h lines hold); tests |
| R2 arm after a stopped start | fixed (boards, version, self-test and C SEEK in this process); test |
| T1 H latch / T2 survivors | tests added (M35 now fails 7) |
| S7 H first on exits | fixed (H in the signal handler, reentrant lock, second Ctrl-C ignored, best-effort console-close handler); tests (not on Windows) |
| S8 / R4 loop stall 100 ms absolute | fixed; test |
| (host, added) blocking `ser.flush()` after every send | fixed: `TeeSerial.flush` is a no-op for the session (pyserial's `serialwin32.flush` polls `out_waiting` with 50 ms sleeps; tcdrain on Linux), `TeeSerial.drain()` runs only in `Link.close()` after the final H, and `send_h` no longer flushes. Tests: a fake serial whose flush sleeps 0.2 s, `send_t` / `send_h` return in < 10 ms through the tee and through the real SDK. A3 service gaps now ≤ 36 ms; A3 runs at PLAN's 100 ms with no override |
| S9 telemetry plausibility | **open**: not in this round's list; per-joint ages and a jump filter remain a follow-up |
| S10 stage table asks + H | fixed; test |
| S11 settings ranges, jog cap | fixed (incl. the C1 posture counts, the up-step force, settle frames, B3 rates, B5 low); tests |
| N1 history cols 6-7 | fixed (kept, like the omni env); test |
| N2 / N3 A3 checks | fixed (re-home after a real knee stall in the breakaway session; rule sets asserted) |
| N4 floor residual trigger | fixed; test + A3 residual session |
| N5 start self-check + git HEAD | fixed; tests |
| R3 / R5-R7 sheet | done (B1 preconditions, AUDIT 11 / 19, settings procedure, IMU in `status`, Esc everywhere) |
| R8 D3 heights by knee c | fixed; test |
| R9 lag finding | added (finding 6) |
| R10 / S12 stale homes | fixed (ask per hip when stale, 1 s jog with no position stop, post-H watch); test |
| R11 a / b / c | fixed (D2 run-rate gate; B3 operator H recorded as such; the stroke check before the stop-band stop) — a and b untested |
| REPORT figures | the A3 table rebuilt from the final JSON; the 6e-5 claim corrected; aliases removed; 540 / 560 explained |

**The round's own fable·high review** (diff 0130a4b9..99e5567e) found 13 issues:

| # | Sev | Finding | Status |
|---|---|---|---|
| 1 | blocker | C SEEK did not wait for the post-H watch, whose H repeats aborted homing (every A3 session failed at start) | fixed: C SEEK waits for a clean watch |
| 2 | major | a watch that never ended read as clean | fixed: never-ending = not clean, capped at the watch + 2 s; test |
| 3 | major | `d3` after a floor `run 0.80` stepped the loaded legs back to 0.9134 | fixed: `d3` refuses off Neutral; floor `run` starts from the measured posture, and any height change needs D3's gates; test |
| 4 | major | the self-test was skippable through `seek` | fixed: `seek` runs it, `arm` needs it; test |
| 5 | major | REPORT and A3 evidence not updated | done (this file, the final A3 run) |
| 6 | major | 27 of 31 fix-removing mutants survived | tests added for each named removal, except R11 a / b (open) |
| 7 | minor | Ctrl-C mid-step saved before H | fixed: H in the signal handler |
| 8 | minor | stale-home jog stopped on the stale estimate; `homes_stale` never reset | fixed |
| 9 | minor | unchecked settings (C1 posture counts and others) | fixed |
| 10 | minor | a console print could precede the H write | fixed: H first, then the buffer is cleared; an H failure prints CUT POWER |
| 11 | minor | drain cleared the partial line before reading the OS key buffer | fixed (order swapped) |
| 12 | minor | stale `rehome` text, loop-stall wording | fixed |
| 13 | minor, unsure | work between service passes while armed (d3_plan) against the 100 ms limit | fixed: d3_plan services inside its bisection. The one gap A3 then hit (102 ms) was the per-send `flush()`, now removed (Round 2, flush row); the runner records every gap over 30 ms, and B3 reports loop gaps on the laptop |

## Round 3: the host's review of 0437a763 (`runner/HOST_REVIEW_2.md`)

| Item | Status |
|---|---|
| M1 `arm` re-armed after a dirty or unverified watch on one "y" | **fixed**: refused while a watch runs; after a dirty or unverified one, a fresh H, a new watch, stop-and-ask; no override. Tests `test_m1_…`, `test_post_h_gates_…`; A3 `m1_arm_refused_after_a_dirty_watch` |
| M2 Ctrl-C H could deadlock on the recorder lock | **fixed**: `Link.emergency_h` writes straight to the port (never the recorder), recorded later; every recorder acquire timed (50 ms, drops counted); fsync outside the lock. Real-SIGINT tests with the production RLock (recorder lock held; during `send_t`), each under a 1 s SIGALRM guard. REPORT's old "can't deadlock" line corrected |
| M3 survivors N16, N03, N08, N10, M30; hangs M16 / N09 / N11 | **fixed**: a test each (N16 call order; N03 both ways; N08 × 5 commands × NaN / unseen board; R2 parametrized over the 4 preconditions; M30 over indices 0-17 and ±inf / NaN). The scripted console answers an unanswered prompt after 2 s (`quit` at the menu, else `n`), then holds, so no test can hang. Re-run of the host's mutant strings plus 4 of this round's: all 13 killed, the slowest in 47 s |
| C1 knee T with its hip above 560 at the table | **fixed**: refused up front (nothing sent) in `neutral`, `fixed`, `run`, `b2`, `b3`, `b5`, C1's pose; a backstop in `Runner.send_t` refuses a command's first T and aborts (H) a later one. Floor stage unchanged. Test + A3 `c1_knee_t_refused_with_its_hip_out` |
| C2 H repeats waited behind fsync | **partly** (corrected in round 4, S3-3): `_hold` stopped fsyncing, but H #2 and #3 were still sent by the next service pass, so the menu's session save (a synchronous write) and each H's own log row could still delay them, and the test pinned only the flush kwargs. Round 4 sends H #2 and #3 inline, sends every H straight to the port with its row logged later, and moves the session save to a writer thread; `test_c2_h2_and_h3_within_0_2_s_with_a_slow_disk` (250 ms writes and fsync) pins the timing |
| C3 a clean watch is "not driven" | **fixed**: B5's hands-on prompt and the end of C1's loaded step stop on a dirty watch; the sheet says the watch cannot prove H on a joint at rest |
| C4 logging-down checked only in `arm` | **fixed**: one `_arm_link()` for every arming path (`seek`, Neutral after seek, `c1_push`, `c1_loaded_step`, `jog_back`, `arm`) |
| C5 settings ranges | **fixed**: PLAN D6's band, `target_still_s`, D2 durations (A3's short D2 only via the harness's `rehearsal=True`), B3/B4/B5 durations and tolerances, version / commit (one string or exactly three, non-empty), A2's observation choices |
| C6 armed check outside the link lock | **fixed**: `_send_motion` checks inside the lock; every command goes through `_send_motion` or `_write_stop` (the place for fw3's keep-alive) |
| C7 exits | **fixed**: `quit` sends H before the save; Ctrl-C read as a key → H, then KeyboardInterrupt; `out_dir` refused on a network path, a non-fixed drive (Windows `GetDriveTypeW`) or a sync-client folder |
| C8 pending buffer | **fixed**: a message during a prompt re-prints the question and the buffer; a bad answer re-asks; a hold forgets the question |
| C9 S4's A3 posture | **fixed**: A3 runs the floor to 0.80 m, H there, then checks the 5 refusals |
| C10 "past ~560" text | **fixed**: says 540 (20 below Curl only's 560) |
| C11 per-joint age, STILL DRIVEN on one frame | **fixed**: `joint_age` abort (an armed segment older than its board's limit while the board's line is fresh); STILL DRIVEN needs two consecutive driven frames. The jump filter stays open |
| OPERATOR_SHEET `REVIEW fw2 \| Done.` | **replaced** with the host's HOST-1 row |
| fw3 | not this round; send paths funnelled (C6) |

**The round's fable·high review** (diff 6191e25f..41e1c428) found 8 issues, two of them major:

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | major | The two-frame "driven" rule let a watch end clean when a joint's only post-H frame was driven | **fixed**: a joint whose latest post-H frame is driven makes the watch dirty at its end. Test |
| 2 | major | `arm` cleared the dirty result before the fresh H; if that write failed, the next `arm` armed | **fixed**: no pre-clear, and a failed H write leaves a dirty result. Test |
| 3 | minor | The text said "seek or a restart" with no telemetry, but `seek` waits for the same watch | fixed: "a restart" |
| 4 | minor | The recorder's acquire-then-try was not signal-safe | fixed: the timed acquire sits inside the try |
| 5 | minor | The `send_t` backstop makes `table_hip_abort_margin` dead for any T with knees: a hip coasting past 560 aborts with H | **kept** (fails safe). The host's C1 asks for 560; recovery is `seek` |
| 6 | minor | The console re-printed a dead question after an abort, and not the re-asked one | fixed. Test |
| 7 | minor | `expected_commit: ["6cb51640"]` checked only FRONT | fixed: one string or exactly three. Test |
| 8 | minor | Bare `box` / `icloud` folder names refused start; a virtual sync drive reporting "fixed" passes | fixed (names); the virtual drive stays a limit, see Open |

## Round 4: the host's review of a359e70d (`runner/HOST_REVIEW_3.md`)

The laptop's 11-30 logs showed its serial reads arrive in batches (median 0.156 s apart in run 4, max 0.36-0.41 s; 3-25 lines per batch), and every host-time rule false-tripped under them. A3's PTY delivered each line at once, so it could not see this.

| Item | Status |
|---|---|
| B1 follower age false-aborts at every arm | **fixed**: staleness in board time. A follower is stale after > `follower_stale_frames` (3) FRONT frames without a line; a hip / knee after > `joint_stale_lines` (3) of its board's lines without its segment (C11); a board silent for `link_silence_s` (0.6 s, range 0.45-0.7) of host time is a dead link; the IMU is stale after > 3 FRONT frames without it (`imu_max_age_s` retired). Replaying the four 11-30 logs (65 armed minutes) through the monitor: **0 staleness trips** (the round-3 rule: 175-192 per minute). B3 gates on FRONT frames between follower lines and reports the read-batch gaps, frames per board per second and latency in frames apart. **`stand_runner.py soak --seconds 60`** (`snr/soak.py`): opens the port as the SDK does, sends nothing, and prints the batches, their spans, the clock resolution, board rates and the implied limits, from the moment all three boards stream. Tests: monitor board-time tests, `test_b1_*`, the soak's own |
| B2 post-H grace on host time: false STILL DRIVEN | **fixed** (twice, see the review): the first read batch after the H is every line within `post_h_first_batch_s` (60 ms) of the first line received strictly after the write; frames from after it count, minus each joint's first `post_h_skip_frames` (2). Tests with per-line stamps up to Windows' 15.6 ms tick, a line stamped with the write, one batch then silence (unverified), and an undelayed stream (verifies) |
| B3 C1 push validity from one record per pass | **fixed**: per-joint taps give every frame; applied = any EN 1 frame with \|PWM\| ≥ 0.9 × cmd; still = the last `c1_still_frames` (5) driven frames < 3 edges (`c1_still_s` retired; `c1_push_s` must leave room for them). B2's watch and B3's latency read taps too. Test: a still push in batches of 6 frames every 0.3 s is valid |
| B4 `ERR FWD` sends H in every state | **fixed** to the host's policy (Nick may overrule): logged and counted (`status`, the exit line and event); aborts only while armed (`err_fwd_armed`); no H disarmed or during C SEEK, floor passes kept. Every other ERR line aborts in every state. Tests in each state; A3 in each state, both modes |
| B5 A3 must see the batching | **done**: `rehearse.py --batched`; 55 of 55 in both modes |
| M4 hangs (C3a, C4) and survivors (J2, C3b, R02, E05, E03, C7c, E01 / M2a, C2) | **fixed**: the per-test wall-clock guard, the rig's `service()` limit, a kind-aware bounded console fallback and `answers()` default; a test each for J2 (from None and from clean, and during a running watch), C3b, R02 (running / dirty / unverified, and `neutral(after_seek=True)`), E05, E03, C7c, E01 / M2a (the recorder never called), and C2's timing (250 ms log writes and fsync: H #2 / #3 within 0.2 s of H #1 through `_hold` and `abort()`) |
| S3-2 C1 fails open on a missing / NaN / stale hip | **fixed**: each counts as out (stale: its segment, its board's link, or a silent follower) |
| S3-3 the session file | **fixed**: the folder gets `out_dir`'s check at start; saves go to a writer thread (temp file, fsync, `os.replace`), never blocking the loop; errors are said, logged, shown in `status` and at exit; H #2 / #3 inline in `_send_h`, and every H straight to the port with its row logged later. REPORT's round-3 C2 row corrected |
| S3-5 a single driven last frame got no re-send | **fixed**: one more H (and `J<joint> 0`) and one extension; the jogged set carries into the next watch |
| S3-6 C1's first hands-on prompt | **fixed**: waits for a clean watch after the posture H |
| S3-7 `Link.close` | **fixed**: each H on its own. M2's tests are POSIX-only; `serialwin32` shares one OVERLAPPED between writes (see Deviations) |
| S3-8 dropped rows | **fixed**: one console line at the first drop; the total printed at exit |
| S3-9 a refused `c1` lost that leg's pushes | **fixed**: the result is replaced only once the pose is set |
| S3-10 / F4 sheet wording | **fixed**: "restart" when telemetry never returns; window-close H best-effort, don't rely on it; the two writes that bypass the send helpers named |
| F7 B5's 3° left-right tolerance | **fixed**: each reading (ML, MR) within 2° of the angle at that knee's measured c at the H; 5° vs 68° kept as the sign catch (`b5_knee_lr_tol_deg` retired) |
| fw3 compat; the pre-stall rule vs the loaded ramp | not this round (see Open) |

**The round's fable·high review** (diff a359e70d..95f8a536):

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | major | The post-H rule left out only 5 ms after the first batch's first line, but `readline` stamps each line (a batch spans up to ~22 ms; Windows' clock ticks at 15.6 ms): false STILL DRIVEN on one side; on the other, one batch then silence could end clean with no post-H evidence | **fixed**: a fixed 60 ms first-batch window from the first line strictly after the write; test feeders now stamp per line; the reviewer's repros are tests. (The first fix chained batches with a 20 ms join; A3's immediate run then showed an undelayed stream chains into one endless batch and no watch verifies. It was replaced by the fixed window, with a test) |
| 2 | major | A3's batched host dropped the unwritten part of a PTY write (≤ ~9.7 kB per write): 112 torn / fused lines in the batched run | **fixed**: the remainder is kept; every session checks for torn lines |
| 3 | medium | The soak counted the start-up silence as a batch gap, measured no batch span or clock resolution, promised an implied `post_h_skip_frames`, wrote raw.log only at the end | **fixed** (the skip is now a runner choice; the soak's reader is lighter than the runner's, noted) |
| 4 | medium | Session writer failures were silent; `default=repr` stored numpy numbers as strings | **fixed** |
| 5 | minor | A failed H #1 skipped H #2 / #3 | **fixed** |
| 6 | minor | `imu_max_age_s` 0.5 s on host time, under `link_silence_s` | **fixed**: board time |
| 7 | minor | The stale-hip check missed a silent follower | **fixed** |
| 8 | minor | `c1_push_s` 0.2 s leaves too few frames for `c1_still_frames` | **fixed**: cross-checked |
| nits | | tap removal by equality; deferred H rows land after later RX rows in `raw.log`; `WallClockHang` an `Exception`; `joint_line_at` by role | fixed, except the raw.log order: sort by the monotonic column (documented) |

**Mutation spot check** (scratch copies of the tree, the three runner test files that drive the runner, `-x`, a 600 s outer timeout): 36 mutants on the pre-review code (the host's 9 round-3 survivors and hangs, re-sited; C2 ×3; B1-B4 ×12; S3-x ×11; F7; the soak never writing) and 13 + 5 on the post-review code (the review's fixes; the B2 window rule): **all killed, none hangs**, the slowest in 83 s. B2e (the window's range check) survived first and is now pinned.

## Round 5: the host's review of d5d25319 (`runner/HOST_REVIEW_4.md`)

The host's re-check confirmed the batching fixes on the laptop's own logs (0 staleness trips in 64.6 armed minutes, 0 false STILL DRIVEN on 369 real stops, 0 of 2400 good C1 pushes rejected) and found A3 batched not reproducible, B3's gate failing on an old connection, and the post-H window depending on a fast reader.

| Item | Status |
|---|---|
| B1 A3 batched not reproducible (`s4_floor_raw_step_refused_after_floor_h` 3/3 reruns, leg_spread flaky, a D2 `loop_stall` 102 ms) | **fixed and explained.** S4's hips were not left at the start posture by a sleep: **the floor residual rule aborted the 0.80 m ramp ~1.1 s in** (FLHL 0.253-0.265 ≥ 0.25; immediate 0.143), because the batched observation is up to ~0.4 s stale while the hips break away (finding 7). S4 now waits on the hips (settled within 25 of 396.9) or an abort, never a fixed sleep; after a `residual` abort only it is redone once with the plant breaking away at PWM 25, and that is listed as an accommodation. leg_spread: the plant breaks away at PWM 30 (a standing harness setting, in every results file). D2 aborted by `loop_stall` is redone once from D1 and listed. The 100 ms limit is unchanged (Nick's). **The runner's service-pass gap distribution** (every pass; p50 / p99 / p99.9 / max, armed and all) is in `status`, the exit line and event, B3's report, the soak (the main thread runs the runner's 3 ms cadence) and every A3 run (A3's deliberate SIGSTOP stall left out of the worst-case figures). `--load N` runs N busy-loop CPU processes beside A3 |
| B2 B3's gate FAILs after ~17 min (capped lists sliced at `len()`) | **fixed**: `telemetry.Series` keeps the last 20000 values and counts every append; B3 takes `marks()` and reads `since(mark)`. Test: a B3 rate after 20100 lines per follower, with a 5-frame gap in the old history (so the marks are pinned) |
| B3 the 60 ms first-batch window vs a slow reader / the recorder lock | **fixed**: (1) `Recorder.raw` never takes the lock: rows go to a queue written in order by the recorder's writer thread every ~20 ms (`flush` / `close` drain it); (2) the tee reads `in_waiting` before and after every line, and the post-H first batch also runs to the first line after the write that drained the port (a batch ending mid-line counts the previous line as the drain: review M1); never-drained watches say so; (3) the soak reports the read-out spans, the share of read batches that never drain, "no backlog" vs "never 0", an implied `post_h_first_batch_s`, and a NOTE for each; B3's report has the batch spans. Tests: the real reader path with a slow per-byte read and a held recorder lock (the 60 ms window alone false-trips, as the control shows); a batch ending mid-line; every line a drain with a pre-H driven batch inside 60 ms (the floor) |
| N19 vacuous save test | **fixed**: the slow path is `os.fsync` / `os.replace` (asserted called) |
| N30 / N31 C1 push validity negatives | **added**: not applied (PWM 70 < 0.9 × 80), not still (one edge a frame), too few driven frames |
| F2 B2's watch / B3's latency read every frame | **added**: rig tests with batched frames: B2 lag counts the first moved frame inside a batch (10, not the batch's last); B3 latency the range [4, 10] |
| N34 STILL DRIVEN re-send rate | **added**: 7-13 H over 1 s of driven stream |
| N33 `link_silence_s` range | **added**: 0.44 / 0.71 refused, 0.45 / 0.7 accepted |
| N26-N28 never-seen = infinitely stale | **added**: follower, joint, IMU |
| R4-2 a stopped c1 re-run dropped the leg's pushes | **fixed**: the re-run is kept beside the old result (`rerun`) and replaces it only on its own valid PWM-128 push (or on completion); `c1_force_at` counts the re-run's valid pushes too and returns None (D3 refuses) when the re-run tried 128 without a valid push (review M3: the gate can only close) |
| R4-3 a read-timeout split line | **fixed**: held and joined to the next read (never fed alone); a partial older than 1 s is dropped; an over-long one is dropped up to its newline |
| R4-4 C SEEK with every rule off | **fixed**: a board silent for `link_silence_s` or a closed link prints `link silent during C SEEK` at once (no H) |
| T4-2 / T4-9 docs | **done**: a clean watch shows the joints undriven, not that the H arrived; ~0.5 s blind on the laptop (OPERATOR_SHEET and Deviations); the 20 ms-join text replaced |
| T4-6 `follower_stale_frames` 3 has zero margin over a relay loss (a gap of 3) | **done**: the soak notes a max equal to the limit; **if Nick changes B4's armed ERR FWD policy (so a relay loss no longer aborts), raise the limit to 4** |
| T4-7 observation age | **done**: p50 / p95 / max per stage in B4, B5 (each ramp and settled gate) and D2 (shadow and run) |
| T4-8 B3 latency | **done**: a frame range [after the first-batch window, from the send]; nothing gated |
| F3 A3 replays only run 4's start | **fixed**: a random offset per session (seed printed and stored), the 0.41 s splice at the 50th batch, then every 300th |
| fw3 compat; the pre-stall rule (T4-4) | not this round |

**The round's fable·high review** (d5d25319..a7383931): no blocker or major.

| # | Severity | Finding | Status |
|---|---|---|---|
| M1 | medium | The backlog drain is never seen when driver batches end mid-line (17 % of run 4's batches are ~4096 B fills): every watch would end unverified (fail-safe); the soak misreported it | **fixed** (above) |
| M2 | medium | The 60 ms floor under the backlog rule was untested (mutant `after = td` survived) | **fixed**: a test through the tee with every line a drain |
| M3 | medium | R4-2: `valid` unpinned (the R4-2 hazard itself); the gate ignored the re-run's evidence; the completion path untested | **fixed** (above), with tests |
| M4 | medium | S4's retry turned any abort into a pass and the count hid it | **fixed**: residual aborts only; every accommodation is listed in the summary line and JSON |
| minors | | A3's worst gap swamped by its own SIGSTOP; nothing tested the writer thread or B3's marks; raw.log can lose ~20 ms on a hard kill; R4-3 partial age / overflow tail | fixed (the hard-kill loss is in Deviations) |
| nits | | `first_drain_after` scanned from the left; `win_ages` stopped with `ages` | fixed |

**A follow-up fable·high check** of the commits after the review (f8699f9f..cbeda0be: the torch pin, the A3 step-target handling): no critical or major.

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | low-medium | A3's batched step-target branch (a firmware win accepted as T4-4) had never run and passed unconditionally | **fixed**: accepted only when the runner's own pre-stall check passed and fired within 0.5 + 0.42 + 0.25 s of PWM ≥ 60 (`step_stall_verdict`); `--force-step-stall` (the host delays the runner's bytes 0.9 s from 0.3 s after the step command) ran it: accepted and listed |
| 2 | low | a failed torch pin was silent | **fixed**: a console WARNING at start |
| 3 | nit | the pin test did not check it comes before the first forward | **fixed**, with the warning tested |

**Mutation**: the review's 5 surviving mutants plus 4 of mine on the fixed code (no drain at mid-line ends, the re-run gate, the partial age, the soak's never-drained note): **all 9 killed**, none hangs (the floor mutant after its test read 6 pre-H frames per joint, more than the 2 skipped).

**A3, round 5's gate runs** (ef74ac1e, the final runner and harness; `results/a3_rehearsal.json`, `a3_rehearsal_batched_run{1,2,3}.json`, `a3_rehearsal_batched_load16.json`, and the forced run `a3_rehearsal_batched_forcedstall_main.json`; each batched session starts at its own random offset into run 4's gaps, seed stored):

| Run | Checks | Wall | Accommodations | Batched gaps (main) p50 / max | Armed service-pass gaps, worst session: p50 / p99 / max (without A3's SIGSTOP) | S4 floor 0.80 ramp max residual |
|---|---|---|---|---|---|---|
| immediate | **55/55** | 416.4 s | none | - | 3.5 / 4.5 / 5.0 ms | 0.143 |
| batched 1 | **55/55** | 437.5 s | none | 0.160 / 0.42 s | 3.5 / 4.5 / 5.0 ms | 0.233 |
| batched 2 | **55/55** | 452.5 s | S4: residual abort 0.251, redone at breakaway 25 | 0.158 / 0.42 s | 3.5 / 4.5 / 5.0 ms | 0.251 → 0.161 |
| batched 3 | **55/55** | 420.7 s | none | 0.160 / 0.42 s | 3.5 / 4.5 / 5.0 ms | 0.195 |
| batched beside 16 busy CPU processes (`--load 16`) | **55/55** | 462.1 s | S4: residual abort 0.253, redone at breakaway 25 | 0.160 / 0.42 s | 3.5 / 4.5 / 5.5 ms | 0.253 → 0.192 |
| batched, main session, `--force-step-stall` | **37/37** | 276.8 s | T4-4 forced (the runner's pre-stall fired after 0.52 s of PWM ≥ 60; the delayed H lost to the firmware's ERR STALL; re-homed); `rule_floor_envelope_commanded`: residual abort 0.269 first, redone at breakaway 25 | 0.158 / 0.42 s | 3.5 / 4.5 / 5.0 ms | 0.195 |

No armed gap over 100 ms in any run apart from A3's own 0.35 s SIGSTOP (`rule_loop_stall`). The only accommodations in the gate runs are the floor residual race (finding 7: 2 of 4 batched runs hit 0.25 on S4's plain 0.80 ramp); the forced run shows the T4-4 branch works and is reported. In 3 of the 4 batched gate runs (and the forced run) the blocked hip on the ramped target lost its home to the firmware's ERR STALL (T4-4, re-homed as in round 4). The standing harness setting (leg_spread's plant breakaway 30) is in every results file.

**Earlier gate sequences this round, kept for the record** (superseded by the fixes they led to):
- On cbeda0be: all five 55/55 with no accommodations (then the follow-up review below).
- On ffeed01d / 2c84e082 (the follow-up review's harness fixes): a batched run's main session stopped when `recover()` waited only 0.3 s after moving the plant to Neutral (the runner, still seeing the old batched counts, rightly refused a floor move): now 1 s; the first forced run never forced (the delay hung off a prompt that did not come); the second forced run failed because the harness read the wire 0.3 s after the abort while the forced H was still held back (now up to 2 s); one batched run failed `rule_floor_envelope_commanded` on a residual abort first (finding 7: floor ramp cases that test another rule now redo once after a residual abort, listed). Immediate stayed 55/55 throughout.
- On f8699f9f-fcba30cb: immediate 55/55 and batched 1 55/55, then batched 2 failed in the main session: on B2's blocked **step** target the firmware's ERR STALL beat the pre-stall H under batching (T4-4 on a step target, not only the ramp) and arm was refused (home lost). The harness now re-homes that case in batched mode and lists it as an accommodation; it stays a strict check in immediate mode.
- On 03098ea6: immediate 55/55; batched 1 54/55 (the residual session counted D1's last T, which the host logged a few ms late: a harness race, now a 0.3 s wait as the main session has); batched 2 55/55 with one accommodation (the S4 ramp's residual abort at 0.259, redone at breakaway 25); batched 3 55/55; **under `--load 16` 50/52: two `loop_stall` aborts (114 and 124 ms)**. Cause: the runner left torch's default intra-op threads (16 here), and a forward beside busy processes took 65 ms median, 109 ms p99 (measured: 28 busy processes; 1 thread: 0.46 ms / 2.7 ms). **The runner now pins torch to one intra-op thread** (recorded in its start event; tested); the worst armed gap fell from 33-91 ms to 5.5-6.5 ms in every run, loaded or not.


## Round 6: the host's review of 16c8efb6 (`runner/HOST_REVIEW_5.md`)

The host reproduced every round-5 gate and found one medium (D3's force gate could reopen), a safety-path regression (no H re-send while a watch waits for a drain), three soak / B3 readings that mislead on a slower reader, A3 retries that ran where they should not, and 13 mutation survivors.

| Item | Status |
|---|---|
| A1 D3's force gate can reopen | **fixed**: a PWM tried on a C1 leg without a valid push marks that leg (`session.results["c1_tried_unverified"]`, saved with the session). It is set before the jog is sent (so a jog never recorded: a dirty post-H watch, a Hold at the scale prompt, a crash after the mark is saved: round 7 A makes the push wait, disarmed, until session.json holds it) and on every invalid push; it is cleared only by a valid push at that PWM on that leg, in any later run; it is independent of both adopt paths. `c1_force_at(pwm)` is None while any leg holds it. Every run of every leg is kept (`c1_runs`), so session.json keeps re-run 2's 31 kg. The unfinished re-run join (M28, unreachable through `c1()`) is gone with the `rerun` key. Tests: the three-run sequence (both third-run variants), a first run with only invalid 128 tries beside another leg's 20 kg, an invalid 128 then a stop, a 128 jog sent but never recorded (real `c1_push`, dirty watch), and a re-run measuring 22 kg reopening at 22 |
| A2 a never-drained watch sends no H | **fixed**: the wait for the drain is capped at t1 + max(3 × `post_h_first_batch_s`, 0.3 s) (`telemetry.post_h_drain_cap_s`, anchored at the first line after the write). Past the cap, or at the watch's end if that comes first, STILL DRIVEN is judged on the frames past the fixed window (H and `J<joint> 0` re-sent, driven joints listed, "could not be placed after it" in the message); a drain seen later still decides the verdict, and with no drain by the end the watch is unverified, never clean. (Round 7, R6T-1: on the laptop's 11-30 logs the cap also passes with an instant reader on about 5 % of watches, because a mid-line drain is reported only when the next delivery's first line completes, 0.09-0.36 s later; harmless, since no frame is past the window then: 0 re-sends.) Tests: a never-draining reader with a driven joint (H and `JFLHL 0` re-sent, not clean, the wording), a drain after the cap with undriven frames (clean), and a watch that ends before the cap (the extend-once re-send) |
| B1 the soak's never-drained note on a slower reader | **fixed**: derived from the drains: every stretch without one (between successive drains, and before the first / after the last: review r6) against `telemetry.undrained_limit_s` (`post_h_watch_s` less `post_h_skip_frames` + 2 frames: 0.8 s by default), derived from the settings that bound the runner's own watch; the 5 ms-join count is gone; "the backlog never read 0" kept. Tests: lines 6 ms apart each draining (no note), a real undrained stretch, one of 0.9 s (between the limit and the watch), a reader that drains early and then never |
| B2 CRLF mid-line drain one byte short | **fixed**: each soak row carries the raw byte length; a mid-line drain is `before < raw bytes`. The implied `post_h_first_batch_s` is 1.5 × p99 + 15 ms (not the max), never below 0.03, with a NOTE above the settable 0.15. Tests: `before = raw − 1` makes the previous row a drain; one 0.33 s fill among 200 does not set the implied value; 0.2 s read-outs are flagged |
| B3 B3 / status "batch span" reads 0 on the laptop | **fixed**: the tee stamps each line with `perf_counter` too and `Link` keeps each read-out's span (first line after a drain to the draining line: `Link.readouts`, a `Series`); B3 (per rate, by mark) and `status` print it as "read-out span (backlog, perf_counter)", or "no backlog reported". The 5 ms-join span is retired from telemetry, B3, status and the soak; receipt batches are labelled "5 ms join"; the soak's implied `batched` comes from the drain intervals (the 5 ms join only when the port reports no backlog). Tests: a 30 µs/byte reader through the tee reads out above 60 ms; the same on a 15.6 ms-floored `time.monotonic` does not read 0; status says "no backlog reported" |
| C1 A3 retries outside the modes that need them | **fixed**: the residual redos (abort_case, S4) only with `--batched`; the D2 loop-stall retry only with `--batched` or `--load` > 0; otherwise the check fails as before |
| C2 unlisted retries, widened waits | **fixed**: every `rearm()` refusal and every `rehome()` retry is an accommodation with its refusal line and try number (`rearm_retries`, `rehome_retries`, `rehomes` in the results); the abort's own H (the first logged from 0.5 s before its ABORT line) must reach the wire within 0.3 s after the line (`h_after_abort_line_s`), except the one case the forced run holds back (`rule_pre_stall_step_target` under `--force-step-stall`); before a residual redo the first abort's H-on-wire and T-after-H are recorded (`residual_redos`) and judged (no H, or a T after it, fails the case). The optional wire-time bound on the T4-4 acceptance is not added. Tests (fake runner and host): the residual redo only when batched; a late H fails outside the held-back forced case |
| C3 A3's "max without the SIGSTOP" was p99.9 | **fixed**: `GapHist` keeps the exact 16 largest gaps (no 30 ms floor); A3 drops the k injected stalls from that list and reads the true max (k = 0: the max). Test: a 13.7 ms gap under the old 30 ms floor is the reported max |
| D tests for 13 survivors | **added**: M16 (a batch ending on a newline drains only at its last line), M34 (the next whole line after an over-long one is fed), M33 (a partial ages from its first fragment), M36 (closed link during C SEEK: "the link is closed", board `link`, no H), M37 / M38 (one warning per silence, a second when it returns), M04-M08 (window counts in the monitor state and the read-out mark; B3 with two rates, each rate's counts its own), M19 (`first_drain_after`), M22 (the never-drained note and console wording), M14 (the raw queue stays at its cap and counts drops). M28 settled under A1; M12 / M15 left as equivalent |
| E R4-3's aged partial; `Series.since()` past the cap | **fixed**: the partial-line rules are one class, `telemetry.LineJoiner`, used by the tee and the soak's reader alike. After an aged head is dropped, the line its tail completes is delivered only if it starts a line (a role tag, SENS / ERR / CAL / VER, a boot line: `telemetry.starts_a_line`); a newline-less fragment after it is held, not discarded, so a glitch fragment cannot swallow the boot banner (review r6). `Series.lost(mark)` / `RobotState.lost(marks)` (and the read-out series): B3 FAILs a rate whose window lost values instead of reading it as whole |
| fw3 compat; D4 | not this round |

**The round's fable·high review** (16c8efb6..3de8ec9b): no critical or major; nothing above minor on the safety lens (no path reopens the force gate, no watch ends clean without a drain, the reader thread gains no raise or block).

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | medium | the soak ignored the stretch after the last drain (and before the first): a reader that drains early and then never would print no NOTE | **fixed** (B1 row), tested |
| 2 | minor | after an aged head, a newline-less glitch fragment set discard-to-newline and swallowed the boot banner (round 5 fed glitch + banner, which still matched) | **fixed**: `LineJoiner` holds the fragment and judges the completed line (E row), tested |
| 3 | minor | `undrained_limit_s` is the soak's only; "shared with the runner" overstated it; `FRAME_S`'s comment said 50 Hz | **fixed** (docs: derived from the same settings; ~19.5 FRONT frames a second) |
| 4 | minor | the first residual abort's T-after-H was recorded but not judged | **fixed** (C2 row) |
| 5 | minor | the late-H check used the first H after the injection (an earlier H made it vacuous) and was off for the whole forced run | **fixed** (C2 row) |
| 6 | minor | a pre-round-6 session.json `rerun` with invalid 128 tries read the old kg | **fixed**: `c1_force_at` still honours it, tested |
| 7 | nit | the end-of-watch drain cut could differ between joints; "frames arrived" said with no frames | **fixed**: the cut is taken once per service pass (`_post_h_cut`); the message says "no telemetry" when none came |
| 8 | nit | B3's truncation guard missed the read-out series | **fixed** |
| 9 | nit | `GapHist`'s top list in every console print | **fixed**: only in the exit event (`stats(top=True)`) |
| 10 | nit | REPORT placeholder / old result files | the runs below |

**Mutation**: the review named survivable mutants of the round's tests; tests were added for each, and 11 targeted mutants (the drain cap's anchor and size, the mid-line read-out stamp, B3's truncation guard, the soak reader's raw length, the joiner's tail rule, per-leg mark clearing, the undrained limit and tail, A3's batched-only redo and late-H check) are **all killed**.

**A follow-up fable·high check** of the fix commit (02a40e4f): all nine fixes correct, no safety regression (the `LineJoiner` keeps R4-3's semantics; with a known backlog and no drain the watch cannot end clean; the `own` H window has no source of a foreign H and fails closed). It found five fix halves without a test (the residual redo's first-abort judgment, the abort's own H vs an earlier one, B3's read-out truncation, the soak's undrained start, the "no telemetry" wording), the soak docstring still calling the limit "the runner's own", and two hygiene points (the harness tests patched the global `time.sleep`; one wall-clock bound had 0.3 s of slack). **All fixed** in d6c134a5: a test for each half, and the five mutants it named are killed. Noted, not changed: an ABORT line reaching the harness more than 0.5 s after the abort's H would fail the case as "no H" (fails closed; the measured lead is about 0.1 s).

**A3, round 6's gate runs** (02a40e4f, the final runner and harness: d6c134a5 after it adds tests and a docstring only; `results/a3_rehearsal.json`, `a3_rehearsal_batched_run{1,2}.json`, `a3_rehearsal_batched_load16.json`, and the forced run `a3_rehearsal_batched_forcedstall_main.json`; round 5's `a3_rehearsal_batched_run3.json` removed). The max column is now the true armed max without A3's SIGSTOP (C3), not p99.9:

| Run | Checks | Wall | Accommodations | Batched gaps (main) p50 / max | Armed service-pass gaps, worst session: p50 / p99 / **max** (without A3's SIGSTOP) | S4 floor 0.80 ramp max residual |
|---|---|---|---|---|---|---|
| immediate | **55/55** | 416.1 s | none | - | 3.5 / 5.0 / **5.3 ms** (main) | 0.143 |
| batched 1 | **55/55** | 438.3 s | none | 0.158 / 0.41 s | 3.5 / 4.5 / **13.7 ms** (main) | 0.200 |
| batched 2 | **55/55** | 437.0 s | none | 0.160 / 0.42 s | 3.5 / 4.5 / **6.3 ms** (main) | 0.227 |
| batched beside 16 busy CPU processes (`--load 16`) | **55/55** | 449.2 s | none | 0.158 / 0.42 s | 3.5 / 4.5 / **13.4 ms** (main) | 0.229 |
| batched, main session, `--force-step-stall` | **37/37** | 263.7 s | T4-4 forced only (the runner's pre-stall fired after 0.64 s of PWM ≥ 60; the held-back H lost to the firmware's ERR STALL; re-homed) | 0.160 / 0.42 s | 3.5 / 4.5 / **6.6 ms** (main) | 0.229 |

No accommodation in any gate run but the forced one; no rearm or re-home retry in any run (each re-home homed on its first `seek`); no armed gap over 100 ms apart from A3's own 0.35 s SIGSTOP. Every abort's own H was on the wire 0.09-0.10 s **before** its ABORT line (`h_after_abort_line_s`, 16 cases a run; the forced run's held-back H +0.82 s). The floor residual race (finding 7) did not reach 0.25 this time (S4: 0.20-0.23 batched), but the margin is the same as round 5's. In every batched run the blocked hip on the ramped target lost its home to the firmware's ERR STALL (T4-4, re-homed as before).

**Earlier gate sequence this round** (superseded): on 3de8ec9b, before the review fixes, immediate and batched 1 were 55/55 with no accommodations (5.1 and 6.7 ms true max); the sequence was stopped there so that every gate ran on the fixed code. An immediate run on 02a40e4f (55/55, 11.9 ms max) was repeated because a mutation check briefly edited runner sources while its last session started; the table's immediate row is the repeat.

## Round 7: the host's review of fdc054e0 (`runner/HOST_REVIEW_6.md`)

The host accepted round 6 (its gates reproduce; no critical, major or medium survived) and sent one minor fix, tests for the mutation survivors and nits.

| Item | Status |
|---|---|
| A A1's mark not on disk when the jog goes out | **fixed**: `c1_push` sets the mark and waits for session.json to hold it **before** `_arm_link`, still disarmed: `steps.c1_mark_durable` saves, then `r.wait(..., until=session.flush(timeout=0))` services the link for up to `C1_MARK_FLUSH_S` = 2 s (no blocking flush, so no loop stall once armed). A write that fails (`write_error`, e.g. PermissionError from antivirus) is saved again within the same 2 s (check, below). Still pending or failing at the end: the push stops with nothing of it sent (`c1 stopped: ... not sent ...`, re-run `c1 <LEG>`; check, below), and the push takes back the mark it set. Tests: a blocked `os.fsync` stops the push with no `J` byte; the mark is in session.json at `send_jog` and when `JFLHL 128` reaches the wire, with a 0, 50 and 200 ms disk (N09; the 200 ms case kills a blocking flush) |
| B the drain cap's 0.3 s floor (N11, N13) | **tested**: `post_h_drain_cap_s(Settings()) == 0.3`; a ~0.24 s pre-H read-out then a drain ends clean, no STILL DRIVEN, no re-sent H (0.2 floor: false-dirty); a never-draining port says STILL DRIVEN between t1 + 0.29 and 0.48 s (0.5 floor: later) |
| B A3's D2 loop-stall gate (N61, N62) | **tested**: fake child, (BATCHED, LOAD) = (F, 0) raises; (F, 16) and (T, 0) redo once, one `loop_stall_retries` entry, one accommodation; an abort other than a loop stall never retried |
| B rearm / rehome retries (N63, N64) | **tested**: the first `arm` / `seek` without its event: one accommodation, one `*_retries` entry with the refusal line, try 1 |
| B S4's BATCHED gate (N60) | **factored and tested**: `rehearse.residual_redo_allowed(line, rule, batched)`, used by S4's ramp and `abort_case`; tested both ways (batched, immediate, the residual rule's own case, no line, other rules) |
| B B3's clock and per-rate mark (N37, N39) | **tested**: `time.monotonic` floored to 50 ms, a ~22 ms read-out reads 0.015-0.048 s (a monotonic stamp reads 0 or 0.05); two B3 rates with different read-out counts each report their own `n` |
| B the soak's implied values (N33-N35) | **tested**: lines 6 ms apart draining every 0.2 s: `batched` from the drain intervals; p99 0.005: implied 0.03; implied ~0.2 with `post_h_first_batch_s` 0.15: the out-of-range NOTE fires alone |
| B a never-drained, undriven watch (F1) | **tested** (the fix check's probe, and with `post_h_watch_s` 0.5 / `post_h_first_batch_s` 0.15, the watch ending before the cap): not clean, all 12 joints unverified, the never-drained note, never "no telemetry" |
| B the soak reader's joiner age (N57) | **tested**: a fragment, 1.2 s of nothing, the banner: the banner row is clean, `partials_dropped` 1 |
| B optional N72, N53 | **tested**: 16 in GapHist's top after 20 adds; a 4096-byte partial held, 4097 dropped. N19 (the cut re-taken per joint) **not added**: it only delays one joint's mid-watch judgment by one 3 ms pass, and a test would pin `_post_h_service`'s internals |
| C S6-3 a redo's first abort and the 0.3 s H bound | **fixed**: the first abort's `h_after_abort_line_s` recorded in `residual_redos` and judged against `H_AFTER_ABORT_MAX_S`; tests at 1.6 s and 0.4 s (fail) and 0.1 s (redo) |
| C S6-4 session.json growth | **fixed**: `c1_runs` keeps every run without `samples` or `replaced` (`steps._c1_lean`); the samples stay once, in the adopted result and its `replaced` chain (every frame is also in the recorder's raw log). `json.dumps(indent=1)` on this desktop, with an A3 main session's B / D results: two legs re-run once, 1 try a PWM, 48 kB in 1.0 ms (round 6's layout: 106 kB, 2.2 ms); six legs re-run once, 3 tries a PWM, 403 kB in 8.7 ms (922 kB, 19.6 ms). The mark's save in `c1_push` now runs disarmed (A), so only D3's armed saves can meet the 100 ms loop stall |
| C S6-5 a legacy first run | **fixed**: `c1_force_at` is also None when an adopted result has tries at the PWM and none valid, or a leg's latest try at the PWM over its `c1_runs` is not valid: the rule no longer depends on the mark alone. Tests: the host's pre-round-6 file (None; 80 still reads 15 kg); c1_runs alone shuts it, a later valid try on that leg reopens it |
| C S6-6 B3's marks before the arm prompt | **fixed**: the marks and `ro_mark` are taken after `r.arm`, just before t0. Test: a read-out reported during the arm is not in the rate |
| C R6T-1 the drain cap's docstring | **fixed**: `post_h_drain_cap_s` and the A2 row say the cap also passes with an instant reader (a mid-line drain reported up to 0.36 s later; harmless) |
| C S6-2 the ramped-target re-home | **fixed**: every re-home is tagged with its case (`rehomes: [{case, tries}]`, also in the run's JSON); the summary line adds "ramped-target home lost (PLAN-expected, D4)" (`rehearse.summary_line`, tested); the gate is unchanged |
| C F2 the soak's undrained limit | **docstring** (`soak.undrained`): the limit assumes frames at frame rate after a drain; only a one-off stall over ~0.59 s followed by a near-maximum drain interval would leave a watch unverified with no note; no modelled regime does it |
| fw3 compat; D4 | not this round |

**The fable·high check** (fdc054e0..23f684e9): no critical, major or medium. A's ordering and races are sound (`_writer` goes to None only under the lock with nothing pending, so `flush(timeout=0)` cannot report a write that has not happened; the disarmed wait ends on a service pass; after a stop the link and monitor are disarmed and `jog_active` is None; `path` None is test-only). `c1_force_at` can neither open wrongly nor stay shut forever. Every mutant HOST_REVIEW_6 names is killed.

| # | Severity | Finding | Status |
|---|---|---|---|
| 1 | minor | the temp file was fsynced but the rename was not: power loss or a BSOD during the push could bring back session.json without the mark | **fixed**: `config.replace_durably` (POSIX: `os.replace` then an fsync of the directory; Windows: `MoveFileExW` with `MOVEFILE_WRITE_THROUGH`), tested both branches. The Windows branch is not run on the desktop |
| 2 | minor | one transient write failure stopped the whole C1 run | **fixed**: retried within the 2 s budget; tests: one failed write then a good one sends the push (also pins `write_error` clearing); an always-failing write stops it after several tries |
| 3 | minor | the mark was set on a push never sent (a stop in the wait or at `_arm_link`): the gate stayed shut until a valid push on that leg | **fixed**: the push takes back its own mark (a mark already there from a sent push stays); tested both ways |
| 4 | minor | a blocking flush and a stale `write_error` were unpinned | **tested** (the 200 ms disk; the failed-then-good write) |
| 5 | minor | three tight timing margins | **widened**: the cap-floor test's drain at ~0.22-0.24 s (asserted below 0.29), B3's span below 0.048, the never-draining upper bound 0.48; each mutant still dies |
| 6 | nit | the `finally` refresh of `c1_runs` unpinned | **tested**: a run whose first push stops keeps its scale answers |
| 7 | nit | S4's call site of `residual_redo_allowed` unpinned (only the helper is) | **left**: reaching it needs `main_session`'s S4 loop against a fake plant; the helper is what HOST_REVIEW_6 asked to share and test |
| 8 | nit | the 0.3 s value itself unpinned (a 1.0 s bound passed 1.6 / 0.1 s tests); the summary line untested | **tested** (0.4 s fails; `summary_line`) |
| 9 | nit | the menu printed "c1 refused (nothing sent)" though the run had sent its posture and earlier pushes | **fixed**: the stop is a plain StopAndAsk ("c1 stopped: ... not sent ...", re-run `c1 <LEG>`) |
| 10 | nit | `Session.flush` read `_writer` twice | **fixed** (one read) |
| 11 | nit | round 5 / 6 `c1_runs` entries are never slimmed | left: no real session exists yet |
| 12 | nit | REPORT not yet updated | this section |

**Mutation** on 42666201 (a detached copy with `firmware/` and `pytest.ini`, so the rehearse tests load; the reviewer found the earlier copy lacked them): **35 targeted mutants, all killed**: the 16 HOST_REVIEW_6 names (N09, N11, N13, N33-N35, N37, N39, N53, N57, N60-N64, N72), the check's six survivors (blocking flush, stale `write_error`, no `finally` refresh, the 0.3 s → 1.0 s bound, the summary string) and the round's own (save after the arm, no `write_error` check, no retry, no take-back / take-back always, no directory fsync, S6-2-S6-6).

**Gates on 42666201** (ad7a454b): the six runner unit files 329 + 1 skipped (isaac_venv) / 328 + 2 (fwtest-venv), no hangs; full `tests/unit` 23 failed, 7669 passed, 195 skipped, 59 errors, the failure set equal to base's (82 = 82); A2 PASS in both venvs (result files unchanged).

**A3, round 7's gate runs** (42666201; `results/a3_rehearsal.json`, `a3_rehearsal_batched_r7.json`):

| Run | Checks | Wall | Accommodations | Batched gaps (main) p50 / max | Armed service-pass gaps, worst session: p50 / p99 / **max** (without A3's SIGSTOP) | S4 floor 0.80 ramp max residual |
|---|---|---|---|---|---|---|
| immediate | **55/55** | 416.0 s | none | - | 3.5 / 5.0 / **7.5 ms** | 0.143 |
| batched | **55/55** | 436.3 s | none (summary: ramped-target home lost, PLAN-expected, D4) | 0.16 / 0.42 s | 3.5 / 5.0 / **6.9 ms** | 0.233 |

No rearm, re-home, residual or loop-stall retry in either run; the batched run's one re-home (`ramped_blocked_joint_aborts`) homed on its first `seek`. Every abort's own H was on the wire 0.09-0.10 s before its ABORT line (16 cases a run). Finding 7 again: S4's batched residual 0.233, under 0.25 with no abort.

**Earlier gate sequence this round** (superseded): on 23f684e9, before the check's fixes, the units passed (322 + 1 / 321 + 2) and A3 immediate was 55/55 with no accommodation (12.7 ms true max); the sequence was stopped during the batched run so that every gate ran on the fixed code.

## Rules A3 does not exercise, and where they are tested instead

| Rule | Test |
|---|---|
| the dead-link limit (addition) | `test_link_silence_is_host_time_for_every_board` |
| follower staleness in FRONT frames, and no trip under batching | `test_follower_telemetry_age_counts_front_frames`, `test_batched_delivery_never_trips_the_staleness_rules`, `test_b1_an_armed_hold_survives_the_laptops_batching` (A3 batched covers the rest) |
| `imu_lost` | `test_m13_a_stale_imu_is_imu_lost` |
| UNKWN-role telemetry | `test_boot_or_role_only_once_armed[UNKWN…]` |
| measured hip outside the floor band | `test_measured_envelopes` |
| `link_lost` | `test_m17_a_dead_port_is_link_lost` |
| tilt by pitch | `test_m11_tilt_by_pitch_alone` |
| pre-stall on a retract | `test_m07_pre_stall_fires_on_retract_too` |
| knee SENS leaving E | `test_m02_a_knee_leaving_E_aborts` |
| non-finite stand action | `test_m30_a_non_finite_action_is_refused` (every index, ±inf and NaN), `test_finite_check_refuses_nan` |
| per-joint segment staleness (C11) | `test_c11_a_stale_joint_segment_aborts` |
| a knee T with its hip above 560 at the table (C1) | `test_c1_a_knee_t_with_its_hip_out_is_refused_at_the_table` |
| the drain before the port closes (A3's PTY keeps the bytes) | `test_n16_close_sends_the_third_h_then_drains_then_closes` |
| the post-H "after H" rule, both ways (B2) | `test_n03_b2_driven_frames_in_the_first_batch_and_the_skipped_frames_are_not_still_driven`, `test_n03_b2_the_third_driven_frame_after_the_first_batch_is_still_driven`, `test_n03_a_watch_whose_only_frames_are_in_the_first_batch_is_unverified` |
| B5's inclinometer check (A3 runs no B5) | `test_f7_b5_knees_are_read_against_their_measured_angle` |
| B3's board-time gate (A3 runs no B3) | `test_b1_b3_gate_is_board_time_and_reports_the_batches`, `test_b1_b3_fails_when_a_follower_skips_frames` |
| post-H prompts answered no (A3 answers every prompt y) | `test_m1_arm_never_rearms_after_a_dirty_or_unverified_watch`, `test_post_h_gates_on_arm_c1_jogback_and_seek` |
| Ctrl-C mid-write (A3 signals only at the idle menu) | `test_m2_ctrl_c_while_the_recorder_lock_is_held_gets_h_out`, `test_m2_ctrl_c_during_send_t_gets_h_out` |

## Open questions for Nick or the laptop

- Does the laptop's Python have torch (CPU) and pyserial? Installing torch is a download only you can approve (D5).
- Where should the recorder write on the laptop? The default is `runner_logs/` under the working directory (`--out`).
- Are the yaw motors fitted, and are the cams at home? The observation assumes both at exactly 0.
- Does opening COM6 still reset FRONT on Windows? The runner assumes it does and homes after connect either way.
- Are the IMU and the battery monitors alive after the flash? The default is IMU zeros (D3).
- D4: should the firmware get a T breakaway floor before B5 / D3 (finding 1)?
- Does the runner's own SDK reader batch the way `stand_drive.py`'s did? The A4 soak settles it, with nothing sent. If it does not batch, the limits simply stay tight.
- Python on the laptop: before 3.13, `time.monotonic()` on Windows steps in 15.6 ms. That quantises the host-time limits (`link_silence_s`, the loop stall) and the 0.5 s C1 push; the board-time rules are counts and do not care.
- B4's ERR FWD policy (abort only while armed) is the host's default and changes PLAN's "any ERR line aborts": Nick may overrule it.
- Open follow-ups: the telemetry jump filter (S9's rest); unit tests for R11 a / b; a sync client that mounts a virtual drive Windows reports as fixed passes the `out_dir` check (pick a plain local folder).
- fw3 (not this round, started 11-30): the host-silence watchdog (~0.75-1 s), a keep-alive, a watchdog-stop line and HOST-1 refusal lines. The runner needs a keep-alive in its two send helpers (armed-and-silent phases: the jog-back's single J, C SEEK's up to 900 s, idle with targets held), handling of the watchdog-stop line, and the compat lists in `HOST_REVIEW_2.md` / `HOST_REVIEW_3.md`.
- **The pre-stall rule against the loaded ramp** (the host's F3, waits for fw3 item 8 and D4): under the robot's weight FRONT ramps 5-10 PWM per frame, so a loaded joint can be pre-stalled before it breaks away; and under batching the firmware's 1.0 s ERR STALL can fire before the runner's H takes effect. A3's batched run shows the second: a blocked hip on a ramped target lost its home although the runner's pre-stall H came first.
- `raw.log` rows: an H's TX row is written on the next service pass, so it can land after later RX rows; sort by the monotonic column.
- **Round 5, for Nick:** the floor residual margin under batching (finding 7) before D3; the 100 ms loop-stall limit, with the service-gap distributions (A3 below; the A4 soak and B3 on the laptop); whether the soak shows read batches that never drain (they would make post-H watches end unverified).
- **Round 6, for Nick:** finding 7 still stands (no batched gate run reached 0.25 this round, 0.20-0.23 on S4, but the host's reruns hit 0.253 / 0.258); the 100 ms loop-stall limit, now with A3's true maxima (5.3-13.7 ms); the soak at A4 now says whether the laptop's reader drains its backlog in time (B1) and how long a read-out takes (B3).
- **Round 7, for Nick:** unchanged from round 6: finding 7 before D3 (this round's batched S4 0.233; the host's reruns 0.205-0.241, earlier 0.253 / 0.258); the 100 ms loop-stall limit (true armed maxima across rounds 6-7 and the host's runs: 5.3-13.7 ms); B4's ERR FWD policy. A (the durable mark) matters before the first C1 push; it does not block A4's receive-only soak.
- **Round 7 items skipped:** none. Not added: the optional N19 test (one 3 ms pass of delay; it would pin `_post_h_service`'s internals); F2 handled by a docstring, as allowed. Left from the check: S4's call site of the shared residual decision is not unit-tested (the helper is); old `c1_runs` entries are not slimmed.
- **Round 6 items skipped:** none. Not added: the optional wire-time bound on A3's T4-4 acceptance (C2's second nit). fw3 compatibility and D4 stay out of scope.
- **Round 5 items skipped:** none. The pre-stall rule (T4-4) and fw3 compatibility stay out of scope as the host said; A3 batched now re-homes and lists it when the firmware's ERR STALL wins on B2's step target too.
