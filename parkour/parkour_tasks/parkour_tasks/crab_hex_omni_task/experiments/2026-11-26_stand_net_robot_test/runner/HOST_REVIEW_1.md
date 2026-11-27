# REQ run1: host verification of 0130a4b9, and the round-2 fix list

Host (build host session), 2026-11-26. Branch `stand-net-robot-runner` at 0130a4b9. Verified in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/` (call it `$V`). Nothing was pushed and nothing in your worktree was touched.

## What reproduced

- **libkrabby_host.so** was rebuilt offline from this branch's `firmware/`, which is identical to 0b2ccfe4. The rebuild is byte-identical to the copy you used (sha256 e0a3e83a…). So A3 ran on the committed hallcal-1125 source.
- **Unit tests:** 59 passed in isaac_venv; 57 passed and 2 skipped in fwtest-venv.
- **A2:** PASS in both venvs. The result JSONs are identical apart from `seconds`.
- **A3:** 39/39 in 316.1 s.
  - The same check set, and the deterministic fields are identical (strokes, the bridge's T lines and fw − oracle).
  - Every latency is within a few ms of yours.
  - `t_after_h` is 0 everywhere.
- **The independent net-path review (fable·high)** found no defect beyond minors:
  - it rebuilt all 570 capture stand rows;
  - it reproduced the golden and the neutral residuals with its own mirror of net_step;
  - it recomputed the posture oracle from sh_kin;
  - it emulated the firmware's T arithmetic over 81,081 knee (S, T) pairs;
  - it traced the laptop's run-time imports: torch, numpy and pyserial only.

## Must fix before A4

### Regressions in the repo's unit suite

Full `tests/unit` in isaac_venv, head against base 4720039f (the merge), with the standard flags. Five tests fail at head that pass at base. The base junit is `$V/logs/unit_wt_base.xml`.

- **G1. Package marker under experiments/.** `tests/unit/test_experiment_layout.py::test_no_package_marker_under_experiments[crab_hex_omni_task]` fails on `runner/snr/__init__.py`.
  - The rule exists so that Isaac's import_packages never imports campaign code at gym registration.
  - The file is only a docstring. Delete it, so that `snr` becomes a PEP 420 namespace package, and move the docstring to the top of `layout.py`.
  - Then confirm that `stand_runner.py --help`, `a3/drive_runner.py`, `a2_port_check.py` and the tests still import `snr` in both venvs.
- **G2. Grad mode switched off for the whole session.** `test_task4_student.py` has 4 failures: test_forward_learn_vision_is_bitwise_unchanged, test_grad_checkpoint_gives_the_same_gradient, test_gru_reset_inside_a_recorded_graph_backpropagates and test_omni_trainer_runs_the_shared_step.
  - They pass alone (31 passed) and fail after `test_stand_runner_net.py`, with "element 0 of tensors does not require grad".
  - Cause: `netpath.py:183` calls `torch.set_grad_enabled(False)`, which switches autograd off for the whole process.
  - Fix:
    - replace it with `with torch.no_grad():` around `load_strict` (the forward already runs under `inference_mode`);
    - make the net fixture restore grad mode;
    - prove the fix with `pytest tests/unit/test_stand_runner_net.py tests/unit/test_task4_student.py`.

### Safety

These are from an unanchored fable·high review. Each was confirmed by an opus·high verifier from code and a harness. The harnesses are in `$V/scratch/safety/` and `$V/scratch/verify-safety/`. Full scenarios and evidence are in the appendix.

- **S1. A logging failure blocks H** (link.py:43-45, recorder.py:41-45).
  - `TeeSerial.write` records before it writes. If `raw.log` raises (disk full, a removed drive), every H path raises before the port write.
  - The same error on RX kills the SDK reader thread. The internal-error handler still prints "H sent".
  - Fix:
    - write to the port first, then record inside try/except;
    - Recorder.raw, event and step never raise: they set a `logging_failed` flag, which the service loop turns into an abort and a stop-and-ask;
    - no recorder lock is held around the port write.
- **S2. H is sent once and never verified**, so a jog or T can outlive it (runner.py:268-308, steps.py:558-586).
  - A lost or garbled follower H, or a line that lost its newline, is not noticed. The firmware's `readStringUntil('\n')` waits up to 1 s per character, so a following `H\n` gets appended to the previous line: `150H` gives toInt 150 and the H is consumed.
  - I checked arduino.ino:718-835: an empty line is a no-op (the default branch reads up to `\n` and prints nothing). So a leading newline is safe, and it ends a stalled half-line.
  - Fix:
    - every H goes out as `b"\nH\n"`, three times about 50 ms apart;
    - after every H, a post-H watch of about 1 s: any hip or knee frame stamped later than H + 150 ms with EN=1 or PWM ≠ 0 re-sends H, plus `J<joint> 0` for a jogged joint;
    - the watch prints a loud `STILL DRIVEN - CUT POWER` line;
    - no next C1 push, jog-back step or re-arm until the watch is clean.
  - Show the fix in A3: drop one H line in the host, or strip a J line's newline, and the joint must still be stopped and flagged.
- **S3. The Windows console's h key dies** when any character is in the line buffer (console.py:65).
  - `drain_input` and `_hold` never clear `WindowsConsole.buf`. A stray key disables h until Enter, and an un-Entered `y` survives into the next question.
  - Fix:
    - clear the partial buffer at the start of every prompt and in every hold;
    - while a ticker or jog is active and no prompt is waiting, any h is Hold;
    - otherwise h is Hold unless the buffer is a prefix of a command that takes joint names (b2, c1);
    - show the pending buffer in the prompt.
- **S4 / R1. On the floor, d1, neutral and fixed send Neutral as one raw 12-joint step.** Two reviewers found this independently (steps.py:662-668, runner.py:94-96 and 556-573, steps.py:74-80).
  - After any floor H at or near 0.80 m, `d1` re-arms and HoldTicker sends hips +137-138 and knees +83 counts in one T, under the body. That bypasses the change limit, the floor envelope, D3's C1-force gate and the step sizing.
  - `run <s>` ramps from a stale limiter state. `run <s> <h>` on the floor needs no D1/D2/C1 pass.
  - Fix (it restores PLAN's rules):
    - On the floor stage, `d1`, `neutral` and `fixed` raise Refused and send nothing unless every hip and knee is within the stop band of the target. The message tells the operator to raise the table to its full 34 in (feet clear) and go back through the table stage: `rehome`, or `stage table` → `neutral` → `stage floor` → `d1`.
    - Every floor target goes through the bridge: change limit seeded from the measured positions, plus the floor envelope. No HoldTicker sends raw targets on the floor.
    - `run` with a height on the floor needs the same in-process passes and C1 check as D3.
    - d1 checks the tracking error before it takes its sag snapshot.
  - Show the refusal in A3, from the 0.80 m posture after a floor H.
- **S5. A C1 push counts as valid when the jog never took effect** (steps.py:569-571, 737-745, 761-764).
  - Fix:
    - a push is valid only if the hip's telemetry showed EN=1 and |PWM| ≥ 0.9 × the commanded value in the frames before H;
    - otherwise mark it `not applied` and repeat it;
    - store the scale reading from before the push with each push.
- **S6. Silent fallback to the line console** when stdin is not a Windows console (console.py:146-153, stand_runner.py:35-41). Esc does nothing and h needs Enter.
  - Fix:
    - on Windows, refuse to start unless stdin is a real console, or `--line-console` is given;
    - at start, print which console is active and its hold key;
    - run a hold-key self-test before C SEEK ("press Esc now"; it must register);
    - in LineConsole, any line that contains ESC, or is made only of h characters, is Hold.
- **R2. `arm` after a stopped start** sends targets with no C SEEK, no feet-clear confirmation and a failed version check (runner.py:321-336, 668).
  - Fix:
    - `arm()` raises Refused unless `homed`, `checks_ok['boards']` and `checks_ok['version']` all passed in this process;
    - the stopped-start message names `rehome`, not `home` or `arm`.

### Tests for untested safety properties (mutation run)

37 single-point mutants were run against your 5 unit files. 19 were killed; 18 survived. A3 killed M07 and M18 but not M35. The mutant list, harness and logs are in `$V/scratch/mutation/`.

- **T1. The H latch (M35, link.py:138).** Removing `self.armed = False` in `Link.send_h` survives the unit tests AND A3.
  - A3's "no T after H" checks always re-arm before they send, so they cannot see it.
  - Add a test: after each H path (monitor abort, operator hold, stop-and-ask, tool_h, internal error), every T path sends nothing on the wire until re-arm. The T paths are run, fixed, neutral, b2, d1-d3, HoldTicker and send_t.
- **T2. Kill each remaining survivor** with a unit test. The mutation is shown for each.

| Mutant | Location | Mutation |
|---|---|---|
| M02 | monitor.py:83 | `HIPS_KNEES` → `HIPS` (knee SENS E→x) |
| M07 | monitor.py:155 | `abs(pwm)` → `pwm` (pre-stall on retract) |
| M10 | monitor.py:220 | per-hip direction sign |
| M11 | monitor.py:236 | tilt without pitch |
| M13 | monitor.py:137 | no IMU age check |
| M15 | runner.py:328 | arm's SENS check hips only |
| M16 | runner.py:173 | a buffered H is dropped by drain |
| M17 | runner.py:196 | link_lost disabled |
| M18 | runner.py:283 | bridge stage forced to table |
| M19 | runner.py:240 | a floor H keeps the D passes |
| M20 | runner.py:336 | `reset_limit()` without measured positions |
| M22 | runner.py:205 | late-tick threshold ×20 |
| M23 | runner.py:231 | `_hold` keeps the ticker |
| M30 | bridge.py:82 | no finite check |
| M31 | telemetry.py:207 | an unseen board has age 0 |
| M32 | telemetry.py:222 | a NaN pos is not missing |
| M36 | link.py:131 | close sends no H |
| M37 | link.py:148 | send_t without the [0,1] check |

### Same round: cheap fixes near the safety rules

Do these if each stays small. Any you skip goes to REPORT.md's open list with the reason.

- **S7.** H first on Ctrl-C, Ctrl-Break and every exit, before any save or fsync. Ignore a second Ctrl-C inside shutdown. On Windows, a best-effort `SetConsoleCtrlHandler` for console close.
- **S8 / R4.** The loop-stall rule fires on a service-loop gap over 100 ms absolute (PLAN's number). Tick lateness stays relative to the net period. Fix the unit test that pins 190 ms.
- **S10.** `stage table` asks the "body carried by the table at 34 in, feet clear?" question, and any stage change sends H and disarms.
- **S11.** Validate `runner_settings.json` ranges at load and refuse to start outside them. Cap |pwm| at 150 in `send_jog`.
- **N2 / N3.** The two A3 checks that pass on any abort assert their rule set. `rehome_after_stall` must follow a real stall (lost home) and end with SENS E on all six knees.
- **N4.** Add a separate `floor_residual_trigger` (≤ deadband). Refuse to start unless deadband == 0.25, the trained value.
- **N5.** A start-time numeric self-check of the net path on the laptop:
  - the bridge's counts for stand_action(0, 0.80) within 0.5 of 396.9 / 306.5;
  - the warm-up residual 0.0198 ± 0.002.
  - Also record git HEAD in the start event.
- **R8.** D3 step heights are chosen by knee c (or reduce n), so that no knee step is shorter than B2's reliable step.
- **R10 / S12.** When homes may be stale (any boot or SENS change since the last C SEEK), the re-home jog-back offer asks per hip, whatever the estimate says.
- **R11.** (a) a run-phase rate gate in D2; (b) an operator H in B3 is recorded as `operator H`, not FAIL; (c) the stroke cross-check runs before the stop-band stop-and-ask at Neutral.
- **N1.** History columns 6-7 match the env (it keeps them). This has no effect at the pinned zeros; fix the docstring and the test.

### REPORT.md and OPERATOR_SHEET.md

- **The A3 table was written from the 38/38 run (b2e26e04).** Rebuild it from the final results JSON. The claims check lists every figure (appendix), for example:
  - 31 → 30 T;
  - operator H 10 → 8 ms;
  - 13-55 → 14-53 ms;
  - 153 → 150 ms;
  - 353 → 351 ms;
  - wrong-way 79 → 81;
  - leg spread 33 → 31;
  - 1.6 → 1.65 s;
  - 964 → 1041;
  - breakaway −62 → −61.
- **"The observation choices move the output by at most 6e-5"** is wrong for joint_vel=fd: raw μ moves by up to 0.0144 and a_stand by up to 0.0063. Give the real numbers. Zeros stays the choice.
- **"Every abort rule fired"**: list the rules A3 does not exercise (FRONT age, imu_lost, UNKWN role, the measured-hip floor envelope, …) and how each is tested instead.
- **"All 8 majors fixed and re-tested"**: say which ones have tests.
- The menu still accepts `home`, `hold` and `help`. Remove them, or document them; given S3, removing them is safer.
- The re-home prompt's threshold is 540 in the code but "~560" in the text. Make them agree.
- **R3.** Add PLAN B1's missing preconditions to the sheet's "Before B1":
  - SETUP.md's T acceptance on all 12 joints, and where it is recorded;
  - REVIEW fw2 done;
  - hip mounts inspected (FL's bolts flex at 115-150 N).
  - Also add AUDIT 11: with imu_mode zeros there is no tilt trigger, so watch tilt by eye on the floor.
  - And AUDIT 19: rods run at 0.58 of sim speed, so expect lag.
- **R5, R6, R7.** A settings procedure after B2/B3/B5. The IMU and battery lines in `status`, or say they're in raw.log. Esc is the hold key everywhere on the sheet and in the CLI docstring.
- **R9.** Add a finding for Nick:
  - a uniform 1 s lag on the down-ramp gives a residual of about 0.23, and 1.5 s exits the deadband;
  - expect floor residual aborts on loaded down-steps;
  - read B5's ramp maximum against about 0.15.

## Gates for the round

1. Your 5 unit files in both venvs (new tests included).
2. The full `tests/unit` in isaac_venv, with `PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour:<wt>`, `--continue-on-collection-errors` and `-m "not jetson and not isaacsim and not socketcan"`. The failure set must equal base's (`$V/logs/unit_wt_base.xml`: 23 failed, 59 errors, all environment-related), with nothing new.
3. A2 in both venvs.
4. A3: all checks pass, including the new ones for S2 and S4/R1.
5. A fable·high review of this round's diff only, not the whole runner. Fix or list what it finds.

Commit on `stand-net-robot-runner` as you go. Don't merge, push or touch other branches. Commit this file into the experiment folder as `runner/HOST_REVIEW_1.md`. Put the results and the new HEAD in the first 400 characters of your wrap-up recap, and don't archive: the host re-verifies.

## Still Nick's (not for this round)

- D4: a breakaway PWM floor for T (your finding 1).
- The laptop questions:
  - torch and pyserial on the laptop; installing them is a download only Nick can approve;
  - the recorder directory;
  - whether the yaw motors are fitted and the cams are at home;
  - whether COM6 still resets FRONT;
  - the IMU after the flash.
- The A4 push, after this round passes the host's re-check.

## Appendix: the reviewers' full findings

Verbatim from the review workflow's structured results (findings with scenario, evidence, fix; verifier verdicts where run). Paths in the evidence refer to the host's detached copy `$V/wt_head` at 0130a4b9.

### safety (claude-fable-5-2; verifier claude-opus-5-5)

**S1 [major -> confirmed / major] A recorder write error stops Hold-All from reaching the wire (the tee logs before it writes)** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/link.py:44)

- Scenario: The log folder fails mid-session (disk full: steps.jsonl grows roughly 300 MB/h and raw.log 70 MB/h; a removed or locked drive; any OSError on raw.log). From then on every H path fails: monitor abort, the operator's Esc/h, stop-and-ask, tool_h after a C1 jog, the internal-error handler and shutdown all call Link.send_h -> SDK write -> TeeSerial.write, which calls recorder.raw('TX') first; that raises and the port write never happens. The same error on the RX side kills the SDK reader thread, so the abort it causes cannot send H either. A jog in progress (C1 push) or the last T stays in force. Lesser form: recorder.raw holds one lock around a line-buffered disk write shared with the reader thread, so a slow disk write delays H.
- Evidence: link.py:43-45 `def write(self, data): self._on_tx(time.monotonic(), bytes(data)); return self._ser.write(data)`; link.py:98-102 _on_tx -> recorder.raw; recorder.py:41-45 raw() does an unguarded file write under the lock. Harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/safety/h1_recorder_blocks_h.py (real Link + fake serial): healthy recorder -> wire [b'H\n']; recorder raising ENOSPC -> send_h raised OSError(28), bytes on the wire = []; Link.close() likewise wrote nothing.
- Fix: In TeeSerial.write, write to the port first and record afterwards inside try/except. Make Recorder.raw/event/step swallow OSError (set a 'logging failed' flag that the service loop turns into an abort) so no logging failure can raise on an H path or in the reader thread.
- Verifier: TeeSerial.write calls the recorder before the port write (link.py:43-45). Link._on_tx calls Recorder.raw (link.py:98-102), and Recorder.raw writes to a line-buffered file under the lock with no guard (recorder.py:41-45). With buffering=1 each '\n' flushes, so ENOSPC raises right there, and the port write never runs. Every H path goes through Link.send_h -> sdk.send_command_joints_hold -> ser.write (krabby_mcu.py:635-643): _hold, tool_h, Link.close/shutdown and the menu's internal-error handler (steps.py:95-101). The internal-error handler then prints 'INTERNAL ERROR ... -> H sent' even though no H went out. On the RX side, _on_rx -> recorder.raw raises inside the SDK reader, and the generic except at krabby_mcu.py:418-421 sets running=False. The runner then raises link_lost, and that abort's H fails the same way. The firmware has no command watchdog: T targets stay in force, and a jog keeps driving (manualDrive, actuator_manager.h:368-380), so a C1 push or a jog-back runs on. It needs a fault (a full disk, or the log volume failing), so major.
- Reproduction: /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-safety/v1_recorder.py (the real Recorder with its file handles reopened on /dev/full, the real Link, TeeSerial over a fake port). Output: [healthy] send_h raised=None wire=[b'H\n']; [raw.log full] send_h raised=OSError(28, 'No space left on device') wire=[] link.armed=False; [raw.log full] reader running=False last_error=OSError(28...); [all full] recorder.event raised=OSError(28) as well, so _hold's finally also raises. Minimal fix: write to the port first, then record inside try/except OSError; make Recorder.raw/event/step swallow OSError and set a flag that the service loop turns into an abort.

**S2 [major -> confirmed / major] H is sent once and never verified; after a lost H a C1 or jog-back jog keeps driving and the runner carries on with its prompts** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:301)

- Scenario: C1 push on a follower hip (ML/MR/RL/RR), or jog-back: the runner sends `J<hip> 150`, then one `H` 0.5 s later, sets monitor.armed = False and asks for the scale reading. If that one H does not take effect the jog runs on with no stall guard, stroke stop or timeout. Ways it is lost: (1) the forwarded H is garbled on the follower UART (follower discards an unknown line); (2) the J line loses its newline: the firmware's readStringUntil('\n') waits up to 1 s per character, so the `H\n` arriving 0.5 s later is appended to the PWM token ('150H' -> toInt 150): the jog STARTS when H arrives and H is consumed; (3) the same swallow happens to an abort H that follows a newline-less T line ('0.503H' -> 0.503), leaving T targets in force while the runner prints 'H sent' (B5 inclinometer: hands go near the leg). Nothing in the runner notices: it prints 'NOT still ... repeat' at most and offers the next push.
- Evidence: runner.py:301-308 tool_h and 268-281 _hold: one link.send_h(), then monitor.armed = False; no later check of EN/PWM. steps.py:558-576 c1_push. Firmware: arduino.ino:754-768 (J parse), 775-783 (H), 728 (T payload); AVR core 1.8.8 Stream.cpp:31-40,243-253 (timedRead 1000 ms per char); the host sim's readStringUntil (firmware/sim/host/sim_serial.cpp:102-116) has no timeout, so A3 cannot show it. Harness .../scratch/safety/h3_jog_after_h.py case h_lost: wire = [J MLHL 150, H]; for 3 s after H telemetry showed pwm=150 en=1 and 276 edges of travel; exactly 1 H was sent, no warning, monitor.armed=False. h5_monitor.py (3): same after a monitor abort (RRHL still pwm 100, 290 edges, no further traffic).
- Fix: Send H as b"\nH\n" (the leading newline ends any half-read line) and repeat it 2-3 times about 50 ms apart. After every H keep a post-H watch for about 1 s: any hip/knee frame newer than H + 150 ms with EN=1 or PWM != 0 re-sends H (plus `J<joint> 0` for a jogged hip) and prints a loud 'STILL DRIVEN - CUT POWER' line. Do not offer the next push until the watch is clean.
- Verifier: tool_h (runner.py:301-308) sends one H, sets monitor.armed=False and clears the tracks. Once disarmed, Monitor.periodic and on_joints return [] (monitor.py:94-95, 117-118), so nothing watches EN or PWM after the H. c1_push (steps.py:558-586) goes straight on to the scale prompt and the back-drive read. With a still-moving hip it only prints 'NOT still ... repeat' and offers the next push. jog_back (runner.py:640-658) is the same. The firmware gives no backstop: a jog has no timeout (manualDrive), and FRONT forwards H to the followers with a plain println (arduino.ino:775-783). A follower that receives a garbled line falls through to the discard branch (readStringUntil). The swallow mechanism is real too. J parsing does readStringUntil(' ') and then readStringUntil('\n').toInt() (arduino.ino:754-768), with the default 1 s Stream timeout (no setTimeout anywhere). A J line that lost its '\n' therefore absorbs the 'H\n' that arrives 0.5 s later: '150H'.toInt() gives 150, so the jog starts and the H is consumed. A T payload is parsed with toFloat (command.h:63), so '0.503H' gives 0.503 and an abort H that directly follows a newline-less T is swallowed the same way. All of these need a lost or garbled byte, so major. The operator sheet's 'cut it if a push runs past 2 s' rule is an operator mitigation, not a runner check.
- Reproduction: Code lines: runner.py:301-308 (one send_h, no follow-up), steps.py:565-586 (no EN/PWM check after tool_h), monitor.py:94-95 and 117-118 (disarmed = no rules), arduino.ino:763-765 and 777-782, command.h:63. The reviewer's harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/safety/h3.out, case h_lost: wire [('J','MLHL',150),'H'], 1 H in total; after the H, telemetry showed pwm=150 en=1 and 276 edges of travel; monitor.armed=False; the only runner output was 'NOT still in its last 0.25 s -> repeat'. Minimal fix: send b'\nH\n', repeated 2-3 times. Then watch the hip/knee frames for about 1 s after H; on EN=1 or PWM!=0, re-send H (plus J<hip> 0) and print a loud 'STILL DRIVEN' warning before the next prompt.

**S3 [major -> confirmed / major] Windows console: the h hold key is dead whenever any character is already in the line buffer; the buffer is never cleared by a prompt or an abort** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/console.py:65)

- Scenario: During run / D2 / D3 a stray key lands in the buffer (space bar, a neighbouring key such as g hit while reaching for h, a half-typed command). From then on h is ordinary text: pressing h, even repeatedly, sends nothing and only echoes. The operator sheet's hand rule says 'Send H (key h) before hands go near a leg'. Only Esc still holds. The buffer persists until Enter or backspace: Runner.drain_input and _hold only poll the console, they do not clear WindowsConsole.buf, so a stray key typed minutes earlier still disables h, and a partial typed-ahead 'y' survives into the next question (Enter alone then answers yes).
- Evidence: console.py:65 `if ch == "\x1b" or (ch in HOLD_KEYS and not self.buf)`; runner.py:195-206 drain_input never touches console.buf. Harness .../scratch/safety/h2_console.py with a fake msvcrt: keys [' ', 'h', 'h', 'h'] -> no hold, buf ' hhh'; ['g', 'h'] -> no hold; 'y' typed before a prompt then Enter -> ('line', 'y').
- Fix: Clear the console's partial buffer at the start of every prompt and in every hold. While a ticker or jog is active (no prompt waiting for text) treat any h as Hold. Otherwise treat h as Hold unless the buffered text is the start of a command that takes joint names (b2, c1). Show the pending buffer in the prompt.
- Verifier: In WindowsConsole.poll (console.py:65), h counts as Hold only when self.buf is empty, and only Enter, Backspace or a hold clears buf. Runner.drain_input (runner.py:195-206) and _hold (runner.py:277 clears only _pending_line) never touch console.buf. So any stray character typed earlier disables h until Enter, however many times h is pressed. The prompt docstring and the operator sheet both say input typed before a question is discarded. That holds only for finished lines: an un-Entered 'y' survives drain_input, and a bare Enter at the next y/n prompt answers yes. Esc still holds in every case, and the sheet names Esc as the primary key, which limits the damage. But the sheet's hand rule ('Send H (key h) before hands go near a leg') names h, and the dead h only echoes, with the echo soon scrolled away by ticker prints. That is a delayed or missed hold under an operator typo, so major.
- Reproduction: /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-safety/v3_console.py (fake msvcrt, real WindowsConsole, real Runner.drain_input on a stub). Output: 'space,h,h,h -> [] buf ' hhh''; 'g,h -> [] buf 'gh''; 'then Esc -> [('hold', None)]'; 'y' typed, then drain_input -> 'after drain_input buf 'y''; then Enter -> [('line', 'y')]. Minimal fix: clear console.buf in drain_input and in _hold; treat h as Hold whenever no prompt is waiting for text (ticker or jog active), or unless the buffer is a prefix of a command that takes joint names; show the pending buffer in the prompt.

**S4 [major -> confirmed / major] On the floor, d1 / neutral / fixed send Neutral as one raw 12-joint step (no change limit, no envelope check, none of D3's up-step gates); after a floor H at 0.80 m this is a loaded 138-count stand-up** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:665)

- Scenario: D3 aborts at or near 0.80 m for a reason other than a stall (residual, leg spread, telemetry age, a failed step gate, an operator H). The operator follows the prompts and the sheet: raises the table until it carries the body, then types `d1` (D2 and D3 need D1 again). d1 arms (table question answered yes) and immediately starts HoldTicker(neutral): the first T moves all six hips +138 counts and all six knees +83 at once, pushing the feet down and lifting the roughly 159 kg body off the table. It bypasses the bridge's 25-count change limit and floor envelope check, D3's C1-force precondition, the mount look and per-step sizing. PLAN's rule assumes the next target equals the old one; the runner has no resume-in-place path. Menu `neutral` and `fixed` do the same; `run <s>` ramps up from the stale limiter state, and `run <s> <h>` on the floor needs no D1/D2/C1 pass at all. d1 also takes its hall snapshot after settle() without checking the joints are at Neutral.
- Evidence: steps.py:662-668 (neutral = r.neutral_t; arm; HoldTicker; settle); runner.py:94-96 HoldTicker.tick -> send_t directly; runner.py:556-573 neutral uses posture_t(limit=False); steps.py:74-80 fixed/run. Harness .../scratch/safety/h6_floor.py (floor stage, legs at the 0.80 m posture): prompts were only the table-width question, Re-arm and 'FLOOR: is the table raised'; first T jump = +138 on every hip, +83 on every knee; 5 sends went out before the scripted stop. h8_menu_floor.py (b): `run 3 0.85` on the floor stage sent 31 T (FLHL 524 -> 459) with proc_pass {} and no C1 result.
- Fix: On the floor refuse d1, neutral and fixed unless every hip/knee is already within the stop band of the target ('re-home with the table at 34 in', or add a gated resume that holds the measured posture). Route any floor target change through the bridge (change limit + floor envelope). Require D2's in-process pass and the C1 force check for `run` with a height on the floor. In d1 check the tracking error before taking the snapshot.
- Verifier: d1 (steps.py:662-668) arms, then starts HoldTicker(neutral). HoldTicker.tick calls Runner.send_t directly (runner.py:94-96, 311-319), with no bridge change limit, no floor envelope, no check that the joints are already near Neutral and no warning that legs will move. Menu `neutral` (posture_t with limit=False, runner.py:556-573) and `fixed` (steps.py:74-76) do the same. After a non-stall floor abort in D3 (residual, leg spread, age; the job's own A3 notes say a residual abort fired on a lagging hip), _hold clears proc_pass (runner.py:278-279). The abort text only says to raise the table until it carries the body (runner.py:287-288), and the sheet's table rule says the same. The stage stays 'floor', so the 34 in question in set_stage is not asked again. d3 and d2 then refuse until D1 passes again, which steers the operator to d1. d1 then sends hips +138 and knees +83 counts in one T with the feet on the floor and the body on the table: a loaded stand-up that bypasses D3's per-step sizing, mount look and C1-force gate. PLAN's D1 text does put the belly at the table's full 34 in, where this Neutral would be unloaded, but nothing in d1 asks for or checks that. Floor monitor rules (leg spread, wrong way) stay armed and may cut it short, but only after motion starts. It follows a monitor abort rather than happening in a clean run, so I keep major. The `run <s> <h>` sub-point holds too: it needs no D2 or C1 pass, but it is change-limited through the bridge, so it is lesser. The d1 snapshot sub-point is weak, because d1_gate's tracking-error check would fail the gate later anyway.
- Reproduction: Code lines: steps.py:657-668, runner.py:94-96, 278-279, 284-289, 556-573. The reviewer's harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/safety/h6.out (legs at the 0.80 m posture, floor stage): prompts were only the table-width question, Re-arm and 'FLOOR: is the table raised...'. The first T jumped {'FLHL': 138, 'FLKL': 83, ...} on all 12 joints against max_step_counts 25, and 5 T sends went out before the scripted 'n'. Minimal fix: on the floor, refuse d1/neutral/fixed unless every hip and knee is within the stop band of the target; otherwise require 'table at 34 in' (or re-home). Route floor targets through the bridge's change limit and floor envelope.

**S5 [major -> confirmed / major] A C1 push is recorded as valid when the jog never took effect (no check that telemetry showed the commanded PWM)** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:571)

- Scenario: The J line for a push is lost or garbled (FRONT or the follower link). The hip never drives, so its count 'stood still' and valid = True; the operator types the unchanged scale reading. That push enters results.c1. D3's precondition c1_force_at(128) then reads a falsely low foot force at PWM 128 (< 26 kg) and lets the loaded up-steps go without the stop-and-ask PLAN requires when the legs can lift; D4's force-versus-PWM table is wrong too.
- Evidence: steps.py:569-571: valid depends only on the raw-count span of the last frames. Harness .../scratch/safety/h3_jog_after_h.py case j_lost: every sample had pwm 0 and the push was recorded valid=True, still_span 0, scale 12.5. Consumer: steps.py:737-745 and 761-764.
- Fix: Count a push only if the hip's telemetry showed EN=1 and PWM >= about 0.9 x the commanded value in the frames before H; otherwise mark it 'not applied' and repeat it. Store the pre-push scale reading with each push.
- Verifier: In c1_push, valid depends only on the raw-count span of the hip in the last c1_still_s before H (steps.py:569-571); the PWM and EN in the collected samples are never checked. A J that never took effect therefore gives span 0 and valid=True. The operator types the unchanged scale reading, and the push lands in results.c1. c1_force_at (steps.py:737-745) takes the max scale_kg over valid pushes at PWM 128. D3's precondition (steps.py:761-764) refuses only when that is >= 26 kg, so a falsely low value lets the up-steps go without the stop-and-ask PLAN requires. Because the max is taken across legs, the effect needs the lost push to be the one that would have been highest. The samples (with PWM) are stored, so D4 could catch it after the fact, but the D3 gate reads only 'valid'. This is wrong data that a later decision rests on, under a lost-line fault: major.
- Reproduction: Code lines: steps.py:569-571, 580-583, 737-745, 761-764. The reviewer's harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/safety/h3.out, case j_lost: 'push record: valid=True still_span=0 pwm seen in samples=[0] scale=12.5'; runner said nothing. Minimal fix: count a push as valid only if the hip's frames before H show EN=1 and |PWM| >= ~0.9x the command; otherwise mark it 'not applied' and repeat it.

**S6 [major -> confirmed / major] Silent fallback to the line console when stdin is not a Windows console: Esc does nothing and h needs Enter, with no notice to the operator** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/console.py:146)

- Scenario: On the laptop the runner is started from a terminal whose stdin is a pipe to native Python (Git Bash/mintty without winpty, an IDE run panel, any wrapper that pipes stdin). default_console() returns LineConsole without saying so. The operator sheet says 'Hold All = Esc, at any time'; here Esc is never delivered as a key, an Esc line is plain text, and h holds only after Enter. With stdin closed no key can hold at all. The first emergency key press does nothing.
- Evidence: console.py:146-153 (isatty false -> LineConsole, no message); console.py:95-102 (`if line.strip() in HOLD_KEYS`). Harness .../scratch/safety/h8_menu_floor.py (a): LineConsole given '\x1b\n' then 'h\n' returned ('line', '\x1b') then ('hold', None). Not run on Windows.
- Fix: On Windows refuse to start unless stdin is a real console (or require an explicit --line-console flag). Print which console is active and its hold key at start, and make the start sequence include a hold-key self-test before C SEEK. In LineConsole treat any line containing ESC, or made only of h characters, as Hold.
- Verifier: default_console (console.py:146-153) returns LineConsole without a word whenever stdin is not a TTY, even on Windows where msvcrt imports. stand_runner.py:35-41 uses it and prints nothing about which console is active. In LineConsole, Esc reaches the runner only as part of a line ('\x1b' plus Enter gives ('line', '\x1b'), which is not a hold), and h holds only after Enter (console.py:95-102). If stdin is closed or at EOF (an agent or background launch), the reader thread ends and no key can hold at all. Meanwhile the sheet says 'Hold All = Esc, at any time'. Ways to hit this on the laptop are plausible: mintty/Git Bash without winpty, an IDE run panel, or the laptop Claude session starting it with piped or empty stdin. Each is a setup error, not normal use, so major. It is not run on Windows.
- Reproduction: Code lines: console.py:146-153, 95-102; stand_runner.py:35-41 (no console notice). /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-safety/v3_console.py: LineConsole fed '\x1b\nh\n hh\n' -> [('line', '\x1b'), ('hold', None), ('line', ' hh')]. Minimal fix: on Windows, refuse to start unless stdin.isatty() (or require an explicit --line-console flag). Print the active console and its hold key at start. In LineConsole, treat a line containing ESC, or made only of h's, as Hold.

**S7 [minor] Ctrl-C / Ctrl-Break during a step: session save and three fsyncs run before the exit H; a second Ctrl-C inside shutdown skips H; closing the console window is not handled** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:676)

- Scenario: The operator presses Ctrl-C while a step is driving. KeyboardInterrupt unwinds through the menu's finally (session.save, recorder.flush with os.fsync on three files, tens of ms or more on a laptop disk) before Runner.main's finally reaches shutdown -> H. A second Ctrl-C (double tap, key repeat) that lands inside shutdown before link.close has written H goes straight to sdk.close; stand_runner.py then swallows it and exits 0 with the last command in force. Closing the console window: the CRT delivers it as SIGBREAK and Windows ends the process as soon as that handler returns, so H is unlikely to get out (not tested on Windows).
- Evidence: steps.py:102-105 (finally: save, flush); runner.py:673-683 (shutdown has no SIGINT guard); stand_runner.py:43-52.
- Fix: Send H first: install a SIGINT/SIGBREAK handler that sets a flag the service loop turns into _hold and then exit. At the top of shutdown ignore SIGINT/SIGBREAK and send H before any save or flush. On Windows add SetConsoleCtrlHandler for CTRL_CLOSE_EVENT that writes H and waits for shutdown. Tell the operator in the sheet that closing the window sends no H.

**S8 [minor] Loop-stall rule fires at 200 ms (period + 100 ms), not PLAN's 100 ms, and only after the loop resumes** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/monitor.py:110)

- Scenario: The main thread stalls 100-200 ms while armed (disk, GIL, console). PLAN's trigger 'runner loop stalled for more than 100 ms' does not fire. A stall of any length is only seen once the loop runs again: there is no watchdog thread, so during a C1 jog a main-thread stall lengthens the push by the stall time.
- Evidence: monitor.py:108-112; runner.py:248. Harness .../scratch/safety/h5_monitor.py (1): main loop blocked 150 ms and 190 ms while armed -> no abort; 250 ms -> loop_stall (limit 200 ms).
- Fix: Compare the gap between service passes with loop_stall_extra_s alone (the passes run every few ms regardless of the net period) and keep period + extra only for tick lateness. Consider a small watchdog thread that writes H if the service loop has not run for 150 ms while a jog is active.

**S9 [minor] Telemetry values are accepted with no plausibility check, and freshness is per board line, not per joint** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/telemetry.py:76)

- Scenario: One corrupted character in a line (no checksum): '0.371' read as '0.31' is taken as a 64-count jump. On the floor that is a false wrong-way or envelope H (table up, D1 again); below the thresholds the net runs one tick on a wrong pose. A corrupted raw count inside the 0.5 s window hides a real stall from the pre-stall rule, so the firmware trips first and the home is lost. Separately, a joint whose segment stops parsing keeps its last record forever while its board's line age stays fresh: the net and every monitor rule use the stale position with no trigger.
- Evidence: telemetry.py:76-87 and 158-186 (board_t is updated before the segments are parsed; a failed segment is skipped silently). Harness .../scratch/safety/h7_fuzz.py: 20,000 single-byte corruptions of one LEFT line gave 0 exceptions, but 1,049 lines were accepted with a wrong hip/knee pos, 3,683 with a wrong raw, 2,686 with a wrong pwm. h5_monitor.py (2): MLHL segment unparseable for 2 s with LEFT fresh -> no abort, record 2.0 s old.
- Fix: Track age per joint (jr.t) in the follower/FRONT age rule and in joint_state. Reject a frame whose pos or raw jumps more than a physical bound (about 15 counts per 50 ms frame) unless the next frame confirms it; count rejects and abort on a run of them.

**S10 [minor] `stage table` takes effect with no confirmation and switches the floor triggers and the floor re-arm question off** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:125)

- Scenario: With the robot standing on the floor the operator types `stage table` (a slip, or to re-run a table step). The residual, leg-spread and tilt triggers and the 337-594 hip band stop applying, arm no longer asks about the table, and b2/b3/b5/c1 become runnable while the legs carry the body (b3 steps all 12 joints 80 edges every 10 s).
- Evidence: steps.py:125-135: only `floor` asks. Harness .../scratch/safety/h8_menu_floor.py (b): 'stage table' on the floor stage printed 'stage = table' with no prompt.
- Fix: Ask 'Body carried by the table at 34 in, feet clear of the floor?' before switching to table, and send H / disarm on a stage change.

**S11 [minor] Jog and monitor settings are not range-checked: a slip in runner_settings.json changes jog PWM or duration or switches off a trigger** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:558)

- Scenario: runner_settings.json is edited on the robot after B2/B3/B5 to set the provisional thresholds. A slip in c1_push_s (5 for 0.5) gives a 5 s raw-PWM jog; c1_pwms accepts up to 255 or a negative (retract) value, since only the SDK's +-255 clamp applies; follower_age_s 15 for 0.15 or prestall_pwm 600 silently disables a PLAN trigger. Settings.load checks key names only.
- Evidence: config.py:91-106 (load validates names only); steps.py:531-533, 558, 564-565 use c1_pwms and c1_push_s as given; link.py:159-164 send_jog has no PWM bound.
- Fix: Validate at load: c1_pwms within 60-150 and positive, c1_push_s <= 1.0, follower_age_s <= 0.3, prestall_pwm == 60, net_hz 5-20, max_step_counts <= 50, and so on; refuse to start outside those. Cap |pwm| at 150 in Link.send_jog.

**S12 [minor] Jog-back runs with the monitor disarmed and stops on a position estimate that is stale after a board reset** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:640)

- Scenario: `rehome` after a FRONT reset: counts_from_raw uses the homes of the last C SEEK, so the 'x <= 540' stop may never be reached. The -100 PWM retract then runs until 0.5 s without 3 edges of progress (into a stop) or the 6 s limit, with only ERR and boot rules active (no age, envelope or pre-stall rule), and its single H is unverified (S2).
- Evidence: runner.py:640-658: link.armed = True only, monitor.armed is untouched; stop conditions are x <= target, 0.5 s without progress, 6 s. Sign checked against the firmware: -PWM retracts, raw counts up, x falls.
- Fix: Arm the monitor for the jog with the jogged hip exempt from pre-stall. After a board reset (boot rule fired since the last seek) limit the jog to a short fixed time per confirmation (for example 1 s) instead of the position stop. Apply the post-H watch of S2.

Verified correct:
- Telemetry parsing matches firmware printTelemetry (actuator_manager.h:499-522): name, pos, pot, IS, en, en, pwmL, pwmR, hall, conn; signed PWM = pwmR - pwmL (+ = extend); raw sign matches ACTUATOR_HALL_EXTEND_COUNT_SIGN = -1 (retract counts up).
- bridge.fw_target mirrors firmware setTarget (minStop + (long)(v*range); hip clamp [8, 1059], knee c clamp [25, S-8]); the SDK sends 3 decimals. Harness h4: posture at 0.9134 / 0.80 m gives hips T 0.500 / 0.371 (534 / 396 counts) and knee c 390 / 307 on all six legs, left and right alike, as PLAN's oracle says.
- Action signs: +hip action gives more hip counts on every leg; +0.5 on a left knee and -0.5 on a right knee both give -57.6 c (SIDE applied once); the cam columns never reach the wire.
- Non-finite net output or targets cannot reach the SDK: BridgeAbort in desired_counts / to_t before any send, and Link.send_t re-checks finite and [0, 1] and accepts only hip/knee names. The runner never sends B or the SDK's Neutral, and C only as 'C SEEK'.
- Every motion send passes Link's armed gate; every H path (abort, operator, stop-and-ask, tool_h, internal error, shutdown) disarms the link; no handler that catches Abort goes on to send (b2 re-raises, b3 raises StopAndAsk, c1_loaded_step sends nothing after).
- Every re-arm site sits behind a fresh operator answer: arm() (plus the table question on the floor), the start / re-home confirmations before C SEEK and before Neutral, C1's 'Hand on the power cut' per push, the loaded-step confirmation, the per-hip jog-back confirmation.
- Complete typed-ahead lines are discarded before every prompt, and commands typed while a step runs are dropped at the next prompt.
- Within one service pass, RX-line rules, periodic rules and link-lost raise before the ticker ticks, so no T follows a trigger in that pass; the floor residual rule reads the net output before the send; stale telemetry at arm time aborts on the first pass, before any T.
- Trigger arming and thresholds as coded: ERR lines always; boot / ROLE_HINT / SYNC / 'Krabby Ready' after C SEEK; when armed: SENS leaving E, NaN position, LEFT/RIGHT age > 150 ms, FRONT > 0.5 s, pre-stall (|PWM| >= 60, < 3 edges, 0.5 s), wrong-way, table hip > 580, floor band 337-594, residual >= 0.25 either sign, leg spread, tilt / imu_lost with a live IMU.
- Boot detection: the firmware's 'ROLE: FRONT' (with a space) and '--- SYNC ---' lines are not matched by BOOT_PATTERNS, but 'ROLE_HINT: ...', 'Calibration v2 loaded', 'Krabby Ready' and a rebooting follower's forwarded 'SYNC' lines are, and the FRONT age rule covers the gap.
- C1 jog timing in harness h3: J then H 0.501 s later; both jog sites are wrapped in try/finally H; no print or prompt sits between the jog and its H; jog signs match the firmware (+PWM hip = extend = foot down for C1; -100 = retract for jog-back).
- Firmware semantics read from source: H = holdAll (aborts calibration, stopMotor on all six, forwarded to both followers); J clears the target only on the named joint and nothing but H, J 0, a T to that joint or calibration ends a jog; a T aborts a running calibration; T loop: 12-edge error deadband plus PWM < 20 off (about 20 edges), 1 PWM per edge, cap 150, ramp 5 PWM per 10 ms; stall guard 1000 ms at PWM >= 60 with < 3 edges gives ERR STALL and clears the home; quiet stop after 3000 ms with no line; 'ERR T refused' for a joint with no position; RX buffer 256 bytes (Makefile BUILD_PROPS).
- FRONT forwards T / J / H verbatim to both followers only when leftSerial / rightSerial are set (elected leader); the runner aborts on UNKWN-role telemetry and waits for SENS from FRONT, LEFT and RIGHT before C SEEK.
- The runner's and the SDK's telemetry parsers raised no exception on 20,000 single-byte corruptions (harness h7).
- Exits that reach Runner.main's finally (quit, SIGTERM / SIGBREAK via SystemExit, a single Ctrl-C, an unhandled exception) call Link.close, which sends H before sdk.close.
- Any floor H clears the in-process D1/D2 passes; b2, b3, b4, b5 and c1 refuse in the floor stage; d2 and d3 refuse without this process's passes.
- The knee stroke cross-check at Neutral catches a session S that is about 1 % or more off the firmware's (c from pos against c from raw beyond 3 edges at c about 390).
- No non-ASCII text is printed by the runner package; pyserial is opened with read and write timeouts of 0.5 s (mcu_port.py:34-43), so a port write cannot block the loop for longer than that.
- 44 unit tests (runtime, monitor, bridge) pass at this HEAD under fwtest-venv through masked.sh; the tree was left unmodified.

Not checked:
- Anything on real Windows: msvcrt.kbhit / getwch in the laptop's terminal, the QuickEdit SetConsoleMode call, whether console output can still block (mark mode, Pause key), and whether closing the console window lets any H out.
- pyserial on COM6: write / flush latency (serialwin32.flush polls out_waiting in 50 ms sleeps), and whether the SDK's byte-at-a-time readline keeps up with about 17 kB/s of telemetry while the runner's main loop runs. A backlog in the OS buffer would make old data look fresh, because lines are time-stamped when read.
- The laptop's Python version: before 3.13 time.monotonic() on Windows steps in 15.6 ms, which quantises every runner timestamp (B3 gap and latency numbers, the 150 ms age rule, the jog length by up to 16 ms). time.perf_counter() would avoid it.
- Real firmware timing: FRONT's loop latency before it acts on H (telemetry prints, OLED redraw), follower forwarding delay, and the margin between the runner's pre-stall H and the firmware's stall trip.
- The swallowed-H case (S2) on firmware: reasoned from arduino.ino and the AVR core's Stream.cpp, not executed. The host sim's readStringUntil has no timeout, so it cannot reproduce it.
- A3 (rehearse.py) was not rerun, as instructed; a3/ and a2/ scripts were not reviewed.
- Net equivalence and the 1149-column observation layout (obs.py, netpath.py against the trainer and the env): outside this lens beyond the bridge posture and sign spot check.
- Calibration internals (leg_calibration.h, robot_calibration.h): what C SEEK does with hips past 560, and that it leaves no target in force when it ends, were taken from comments, not traced.
- Live-IMU mode (mount axes, the roll/pitch formula against the real mount) and the tilt rule on hardware.
- Whether follower-age 150 ms and the other provisional thresholds make Neutral or B2-B5 abort repeatedly on the real link (B3 decides).

### requirements (claude-opus-5-5; verifier claude-fable-5-2)

**R1 [major -> confirmed / major] After any floor H, resuming at D1 sends the Neutral posture as a raw step from wherever the legs are, into the floor under the body** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:665)

- Scenario: In D3 an H fires on the floor with the legs at or near the 0.80 m posture (hips ~397, knee c ~307). The trigger can be a step-gate fail, a 'n' at a table or mount prompt, leg spread, or the floor residual. Any H on the floor clears proc_pass (runner.py:278-279), so d2 and d3 are Refused until D1 passes again. Following the sheet, Nick raises the table until it carries the body (not to 34 in) and types d1. d1 asks only about the table width, the re-arm and 'is the table raised until it carries the body?'. It then starts HoldTicker(r, neutral) (steps.py:662-665), which goes straight to send_t with no bridge change limit. On the wire every hip gets T 0.500 (534 counts) from a measured 397: about 137 edges, or 11 cm of leg extension, at up to PWM 150, while the belly rests on the table. The feet drive into the floor, so this is an un-ramped loaded up-move that skips D3's C1 force check, and it can end in an uneven lift or a home-losing stall. PLAN D1 assumes the robot was homed at 34 in with the feet clear ('The joints hold their Neutral targets, so nothing moves'). d1 neither re-asks that nor checks the joints are already at Neutral. Menu 'neutral' and 'fixed' do the same raw step. d3 resets the limiter to 0.9134 (steps.py:777), so it would drive 397 -> 534 at the 25-count change limit, about 250 counts/s.
- Evidence: Harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/requirements/d1_after_floor_h.py: stage floor, disarmed, telemetry at the 0.80 m posture, steps.d1 answered y. Prompts seen: '...28 in...', 'Re-arm (D1)...', 'FLOOR: is the table raised until it carries the body?'. Then 5 T lines went out, the first 'FLHL 0.5 ... FRHL 0.5' (534.5 counts) against a measured 396.9. A floor H mid-D3 is likely: my lag harness (lag_res.py) shows a uniform 1.0 s joint lag on the 0.9134->0.80 ramp gives a max |residual| of 0.233, and 1.5 s gives 0.433, so the floor residual trigger will often fire on loaded down-steps.
- Fix: On the floor stage, d1, neutral and fixed refuse (Refused, nothing sent) unless every hip and knee is within the stop band of Neutral, or unless the operator confirms 'table at its full 34 in, feet clear at Neutral' (the set_stage question). d3 starts its limiter at the height that matches the measured hips, not at 0.9134. The sheet's table rules say to raise the table to 34 in before d1 after a floor H.
- Verifier: The scenario happens as written. Any floor H goes through Runner._hold, which clears proc_pass (runner.py:278-279), so d3 and d2 raise Refused and the runner text and the sheet both point the operator at d1. d1 (steps.py:653-665) asks the table-width question, then arm() asks the re-arm and 'table raised until it carries the body?' questions (runner.py:323-326), then starts HoldTicker(r, neutral). HoldTicker.tick calls send_t directly (runner.py:94-95), bypassing Bridge.to_t, so neither the 25-count change limit nor the commanded-hip floor envelope check applies. arm()'s bridge.reset_limit(meas) has no effect on this path. Nothing in d1 compares measured positions with Neutral, and nothing re-asks 'table at 34 in, feet clear'. The first service pass puts the full Neutral set on the wire: every hip +137 edges and every knee +83 edges from the 0.80 m posture. If the move settles, d1 then prints 'The joints hold Neutral; nothing moves' (steps.py:673-674). Menu 'neutral' (runner.py:561-570) and 'fixed' (steps.py:76 -> hold_mode) send the same raw step after the same two prompts.

Two sub-claims do not hold:
- The d3 clause ('d3 resets the limiter to 0.9134, so it would drive 397 -> 534 at the change limit') is unreachable. d3 needs proc_pass['d2'] (steps.py:752), which every floor H clears, and it can only be regained through d1, which has already driven the joints to Neutral.
- 'Skips D3's C1 force check' is overstated when the H came from inside D3: d3 only runs when the PWM-128 force was under 26 kg (steps.py:761-764).

Severity stays major, at the upper edge. The trigger is an abort in D3 below Neutral with homes intact (a step-gate fail on a quiet-stopped joint, a lag-driven residual trigger, leg spread, a pre-stall H, or 'n' at a prompt). PLAN and the sheet's own A3 notes expect these on healthy hardware, and a correct operator following the sheet reaches d1. It is not a blocker because it needs that prior abort, the operator has just confirmed 'the runner will send targets again', the pre-stall, leg-spread, wrong-way and envelope monitors are armed, and the move is physically close to D3's own planned loaded up-step, with the table directly under the belly. What is lost is the ramp and change limit, the per-step gate and mount look, and the operator's expectation, since PLAN D1 and the d1 text say nothing moves.

REPORT does not list this as open. Its only mention is the design line 'Any H on the floor clears those in-process passes (the body is back on the table)'.

Minimal fix: on the floor stage, d1, neutral and fixed raise Refused unless every hip and knee is within the stop band of Neutral, or the operator confirms the table is at its full 34 in with the feet clear. The sheet's table rules should say the same. The reviewer's d3-limiter change is not needed.
- Reproduction: Harness: /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-requirements/r1_floor.py (with common.py: fake link, telemetry at the 0.80 m posture, floor stage, proc_pass set, then r.stop_and_ask).
Run: masked.sh /home/nickmagus/krabby/fwtest-venv/bin/python -B r1_floor.py <runner dir> <out dir>
Output:
[d1] after the floor H: proc_pass={} link.armed=False wire=['H']
[d1] d3: Refused: D3 needs D2's gate passed in this runner process (since the last re-home or floor H)
[d1] d2: Refused: D2 needs D1's gate passed in this runner process ...
[d1] prompts asked: ['Lift table no more than ~28 in ...', 'Re-arm (D1): the runner will send targets again. Arm?', 'FLOOR: is the table raised until it carries the body?', 'Table lowered, legs carrying the body ...']
[d1] 'nothing moves' text shown: True
[d1] T lines sent: 5
[d1]   FLHL: measured 396.6 counts -> first T 0.500 = fw target 534 (jump +137 edges; bridge change limit is 25/send)
[d1]   FLKL: measured 306.8 counts -> first T 0.491 = fw target 390 (jump +83 edges)
[neutral] and [fixed]: same first T (FLHL 0.500, +137 edges) after only the re-arm and 'carries the body' prompts.
Deciding lines: runner.py:278-279 (proc_pass.clear), steps.py:662-665 (HoldTicker(r, neutral)), runner.py:94-95 (HoldTicker.tick -> send_t, no bridge), runner.py:321-336 (arm checks only the two prompts and SENS E).

**R2 [major -> confirmed / major] 'arm' after a stopped start sends targets with no C SEEK, no feet-clear confirmation and a failed version check** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:321)

- Scenario: The start sequence stops at the version check (a mismatched board), at wait_boards, or at the 'Will the feet clear the floor at Neutral?' prompt (answer n, or Esc). The runner prints "Use the menu ('home', 'arm', 'quit')" (runner.py:668). If FRONT's homes survived the port open, every hip and knee still reads SENS E with a finite pos. That is PLAN's open question 'Does SDK connect, which holds DTR low, still reset FRONT on Windows?', and the case is already 1 in 31 in the traces. arm() checks only the operator's y, the floor table question and SENS E with positions (runner.py:321-336). It does not check self.homed, checks_ok['version'] or checks_ok['boards']. 'fixed' or 'run' then streams T. PLAN A1's sequence (C SEEK and both confirmations before any mode) is skipped, and so is the firmware identity gate. REPORT's fix for review item 18 closed this hole for 'home' only. The same message also tells a Windows user to type 'home', whose first key h is Hold All.
- Evidence: Harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/requirements/arm_bypass.py (FakeLink, VER 'hallcal-1124|hallcal-1125|hallcal-1125 ... 1234abcd|6cb51640|6cb51640', SENS E telemetry): 'STOP AND ASK (H sent): firmware version line ... is not hallcal-1125 / 6cb51640', then menu 'arm' (y) and 'fixed 0.5'. Wire: ['V','H','T','T','T','T','T','T','H']. C SEEK sent: False, homed: False.
- Fix: arm() raises Refused unless self.homed and checks_ok['boards'] and checks_ok['version'] are all true, i.e. a C SEEK and both start confirmations happened in this process. The stopped-start message names 'rehome', not 'home' or 'arm'.
- Verifier: The scenario happens as written, under the precondition the finding states: all 12 hips and knees already read SENS E with finite positions, meaning FRONT's homes survived the port open. That is plausible. The SDK opens with DTR held off (mcu_port.py:42,69: ser.dtr = False), PLAN lists whether this still resets FRONT as an open question, and the followers never reset on a port open. SENS lines repeat every 2 s (actuator_constants.h:55), so wait_boards passes without a reset.

When start() stops, main() prints "Use the menu ('home', 'arm', 'quit')" (runner.py:668). The stop can be check_version's stop_and_ask or an 'n' at 'Will the feet clear the floor at Neutral?'. arm() (runner.py:321-336) checks only the operator's y, the floor table question (not asked in the table stage), SENS E and finite positions. It does not look at self.homed or checks_ok. hold_mode, run_mode and neutral have no homed or checks_ok gate either; only d1 checks homed (steps.py:660) and only home() re-runs the checks (runner.py:619-621). So 'arm' then 'fixed', 'run', 'neutral' or b2-c1 stream T with no C SEEK in this process, no second confirmation, and the firmware identity gate failed. With no homes recorded, check_strokes_at_neutral silently skips every knee (runner.py:593-594, c_raw is None), so the stroke cross-check is lost too.

In the usual case the hole is closed: when FRONT resets on open, its four joints read SENS e with NaN positions and arm() raises Refused, pointing at 'rehome'.

The hint's 'home' cannot be typed on the Windows console. The h is taken as Hold All and the rest arrives as the line 'ome'. That is harmless but wrong.

Severity major: it needs a fault (one board on the wrong firmware, or the operator stopping the start) plus the operator following the printed hint 'arm'. Then joints move on unidentified firmware or without the re-home PLAN A1 puts before any mode.

REPORT does not list this as open. Review item 18 is marked fixed for the 'home' route only.

Minimal fix: arm() raises Refused unless self.homed and both checks_ok flags are true. The stopped-start message should name 'rehome' and 'quit' only.
- Reproduction: Harness: /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-requirements/r2_arm.py (r.main() on a fake link, menu 'arm', 'fixed 0.5', 'run 0.5', 'quit').
Output:
== version mismatch, all 12 SENS E (FRONT's homes survived the port open)
   SAY: STOP AND ASK (H sent): firmware version line 'VER hallcal-1124|hallcal-1125|hallcal-1125 b|b|b 1234abcd|6cb51640|6cb51640' is not hallcal-1125 / 6cb51640 on all three boards
   SAY: start sequence stopped: ... Use the menu ('home', 'arm', 'quit').
   wire: ['V', 'H', 'T', 'T', 'T', 'T', 'T', 'T', 'T', 'T', 'T', 'T', 'H', 'H']
   C SEEK sent: False; T lines: 10; homed=False; checks_ok={'boards': True, 'version': False}
   first T FLHL 0.500 (534 counts) from measured 321 counts
== operator answers n at 'Will the feet clear the floor at Neutral?', all 12 SENS E
   same wire; C SEEK sent: False; T lines: 10; homed=False
== version mismatch, FRONT reset on open (its 4 joints SENS e, pos nan)
   SAY: arm refused (nothing sent): cannot arm: SENS not E ['FLHL', 'FRHL', 'FLKL', 'FRKL'] ...: re-home ('rehome')
   wire: ['V', 'H', 'H']; T lines: 0
typing 'home<Enter>' on WindowsConsole -> [('hold', None), ('line', 'ome')]
Deciding lines: runner.py:321-336 (arm: no homed / checks_ok test), runner.py:668 (hint), runner.py:619-621 (only home() re-runs the checks), console.py:65 (h as first key = hold).

**R3 [major -> partly / minor] Operator sheet omits three of PLAN B1's preconditions (SETUP.md T acceptance on all 12 joints, REVIEW fw2, hip-mount inspection) and AUDIT 11/19** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/OPERATOR_SHEET.md:8)

- Scenario: Nick works from the one-page sheet at B1. PLAN B1 also requires 'REVIEW fw2 done', 'SETUP.md's T acceptance steps passed on all 12 joints' and 'Hip mounts inspected; FL's bolts flex at 115-150 N'. None of these is on the sheet, and the runner does not ask for them. So the runner can stream T to joints whose T path was never accepted. facts_tight.md:350 notes the acceptance has not been recorded as run. The brief also lists AUDIT 19 (stand nets never saw rod-speed DR; real rods run at 0.58 of sim speed) for the sheet, and it is absent. So is AUDIT 11's 'with the IMU dead there is no tilt trigger: the operator watches tilt', while imu_mode defaults to zeros.
- Evidence: grep -i 'setup|accept|review|bolt|0.58|rod speed|tilt' OPERATOR_SHEET.md finds only the 'mount flex' rows (C1/D1/D3) and the IMU note on line 19. The 'Before B1' table (lines 10-19) covers firmware tree id, version line, strokes, net sha, power, table, commands and laptop only. PLAN.md:112-122 lists the missing items.
- Fix: Add rows to 'Before B1': SETUP.md T acceptance passed on all 12 joints (record where), REVIEW fw2 done, hip mounts inspected (FL bolts flex at 115-150 N). Add hand or table notes: with imu_mode zeros, watch tilt by eye on the floor; rods run at 0.58 of sim speed (AUDIT 19), so expect lag.
- Verifier: The omissions are real; the severity is not major.

The sheet's 'Before B1' table (OPERATOR_SHEET.md:10-19) covers firmware tree id, version line, strokes, net sha, power, table, commands and laptop. Three of PLAN B1's preconditions are absent: 'REVIEW fw2 done' (PLAN.md:115), 'SETUP.md's T acceptance steps passed on all 12 joints' (PLAN.md:117) and 'Hip mounts inspected; FL's bolts flex at 115-150 N' (PLAN.md:121). A grep of the sheet for setup, accept, review, fw2, bolt, inspect, 0.58, rod speed and tilt finds only the B2 row's 'AUDIT 9'. No runner prompt asks for them either. facts_tight.md:350 does say the SETUP acceptance steps have not been recorded as run.

AUDIT 19 (rods at 0.58 of sim speed, nets never saw rod-speed DR) is missing, although the brief assigns it to the sheet (CARD:8: 'Items 9, 14 (the blob-id comparison), 18, 19, 23 and 24 go on the operator sheet'). Items 9, 14, 18, 23 and 24 are there. AUDIT 11's 'with it dead, the floor has no tilt trigger and the operator watches tilt' is also absent: the sheet's line 19 says only that imu_mode stays zeros. The brief classes item 11 as code, so that part is a gap against AUDIT, not against the brief.

Mitigations: the brief's own precondition list for the sheet (CARD:318-325) does not name the three B1 items, though it also says 'B1-D3, from PLAN' and that PLAN wins. The sheet opens with 'The spec is PLAN.md'. Mount flex is asked at C1, D1 and each D3 step.

Severity minor: this is a documentation defect. It sends nothing on the wire, misses no hold, blocks no step and records no wrong data. The practical risk is that T acceptance, REVIEW fw2 or the mount inspection get skipped at B1 by someone working from the sheet alone.

REPORT does not list it as open.

Minimal fix: add three rows to 'Before B1' (SETUP.md T acceptance on all 12 joints, REVIEW fw2 done, hip mounts inspected with FL's bolts flexing at 115-150 N). Add two notes: with imu_mode zeros there is no tilt trigger, so watch tilt by eye on the floor; rods run at 0.58 of sim speed (AUDIT 19).
- Reproduction: grep -n -i -E 'setup|accept|review|fw2|bolt|0\.58|rod speed|rod-speed|tilt|inspect|AUDIT' runner/OPERATOR_SHEET.md -> one hit only: line 26 (B2 row, 'AUDIT 9: ask now, before D').
grep -rn -i -E 'SETUP\.md|acceptance|fw2|REVIEW|0\.58|inspect' runner/snr/*.py runner/stand_runner.py -> no hits.
PLAN.md:115, 117, 121 hold the three missing B1 items. AUDIT.md 'Left for implementation' items 11 and 19. CARD_runner_A1-A3.md:8 assigns item 19 to the sheet; CARD:315-325 is the brief's sheet precondition list. facts_tight.md:350: 'the SETUP acceptance steps 1-6 have not been recorded as run on 2026-11-25/26'.

**R4 [major -> partly / minor] Loop-stall rule is twice as loose as PLAN's 100 ms** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/monitor.py:110)

- Scenario: PLAN's trigger is 'the runner loop stalled for more than 100 ms'. monitor.loop_tick fires only when the gap between service passes exceeds period + loop_stall_extra_s, which is 0.1 + 0.1 = 200 ms at 10 Hz. The ticker check (runner.py:248) fires when a tick is more than period + 100 ms late, i.e. 300 ms between ticks. The service loop runs every ~3 ms, so a laptop stall of 100-199 ms (GC, console print, Windows scheduling, USB) never aborts, where PLAN would send H on resume. REPORT lists this as a deviation justified by AUDIT 5 ('relative to the loop period'). It still weakens the PLAN number. The practical effect is bounded, since the rule can only act after the stall ends.
- Evidence: monitor.py:108-113 `if gap > period_s + self.s.loop_stall_extra_s`; runner.py:219 passes self.period (0.1). runner_settings.json: net_hz 10, loop_stall_extra_s 0.1. REPORT 'Deviations': 'fires on service-loop gaps or tick lateness above period + 100 ms'.
- Fix: Fire on a service-loop gap greater than loop_stall_extra_s (100 ms, absolute: that loop's own period is a few ms). Keep the tick-lateness check relative to the net period.
- Verifier: The behaviour is as described; the severity is not major.

Monitor.loop_tick fires only when the gap between service passes exceeds period_s + loop_stall_extra_s (monitor.py:108-113). Runner.service passes self.period = 0.1 s (runner.py:219), and loop_stall_extra_s is 0.1, so the limit is 200 ms. The ticker check fires when a tick is more than period + 100 ms late, which is 300 ms between ticks (runner.py:248). In the harness, main-thread stalls of 110, 150 and 190 ms while armed in hold mode sent no H; 210 ms and 300 ms did. A unit test pins the loose value (test_stand_runner_monitor.py:168: '190 ms < 100 + 100'). So a 100-199 ms stall never aborts, where PLAN's rule ('the runner loop stalled for more than 100 ms') would send H. That holds under any reading of 'relative to the loop period': the service loop's own period is about 3 ms, and the tick check adds a whole extra period on top of the lateness.

The rating falls to minor for four reasons:
- The brief and the audit told the job to do this ('Set the loop-stall limit relative to the loop period', CARD:258, AUDIT item 5), and the exact formula was left to the job.
- It is disclosed. REPORT 'Deviations' says: 'The loop-stall rule fires on service-loop gaps or tick lateness above period + 100 ms (AUDIT 5: relative to the period)'. The threshold is listed as provisional until B3, which measures loop gaps. So it is a declared deviation, not an unlisted one.
- It is tunable without code. loop_stall_extra_s = 0 gives a 100 ms service-gap limit and 100 ms tick lateness at 10 Hz.
- The effect is narrow. Only stalls of 100-200 ms are affected; longer ones still abort. A stall that short puts nothing wrong on the wire. Every other trigger is evaluated on the first pass after it, so the missed H only fails to stop a run on a laptop that hiccups. A stricter limit would also cost false floor aborts on Windows.

Read literally, the definitions make this major (a PLAN-required hold missed on a slow laptop). If the host applies that reading, the facts above stand unchanged.

Minimal fix, if PLAN's number is wanted: fire on a service-loop gap above loop_stall_extra_s (absolute), and on tick lateness above loop_stall_extra_s. Update the pinned unit test to match.
- Reproduction: Harness: /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/verify-requirements/r4_stall.py (Runner on a fake link, armed, HoldTicker at 10 Hz, main thread busy-waits, then one service()).
Output:
settings: net_hz 10.0 period 0.1 loop_stall_extra_s 0.1 follower_age_s 0.15
  main-thread stall   50 ms -> no abort; H sent: 0
  main-thread stall  110 ms -> no abort; H sent: 0
  main-thread stall  150 ms -> no abort; H sent: 0
  main-thread stall  190 ms -> no abort; H sent: 0
  main-thread stall  210 ms -> ABORT: loop_stall: 210 ms between runner loop passes (limit 200 ms); H sent: 1
  main-thread stall  300 ms -> ABORT: loop_stall: 300 ms between runner loop passes (limit 200 ms); H sent: 1
  Monitor.loop_tick gap 101 / 150 / 199 ms -> no trigger; 201 ms -> loop_stall
Deciding lines: monitor.py:110 `if gap > period_s + self.s.loop_stall_extra_s`; runner.py:219 `self.monitor.loop_tick(now, self.period)`; runner.py:248 `now - tk.next_t > tk.period + self.s.loop_stall_extra_s`; runner_settings.json net_hz 10.0, loop_stall_extra_s 0.1; tests/unit/test_stand_runner_monitor.py:165-171.

**R5 [minor] Thresholds PLAN sets from B2/B3/B5 have no in-session way to be applied, and the sheet gives no procedure** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/OPERATOR_SHEET.md:29)

- Scenario: PLAN sets the wrong-way rule from 'B2's stop band', the rate and command scheme from B2-B3, and leg spread 'from B5's unloaded spread'. The monitor reads these only from runner_settings.json at start (stop_band_edges 20, net_hz 10, max_step_counts 25, leg_spread_edges 60). There is no set command. b2_summary's stop band feeds only D1's gate (steps.py:695), not monitor.wrong_way. The sheet's B5 row says 'set leg_spread_edges from the reported hip spread' without saying how (edit JSON, quit, restart with the table at 34 in, re-home), and it says nothing about stop_band_edges, net_hz or max_step_counts after B2/B3. D1-D3 then run on the provisional defaults.
- Evidence: config.py Settings.load is called once (stand_runner.py:138). monitor.py:184,189 use s.stop_band_edges. steps.py:274-275 and 482-483 only print advice.
- Fix: Add a 'settings' row to the sheet: after B2/B3/B5, edit the provisional values, quit, restart with the table at 34 in. Or have the runner warn at 'stage floor' when leg_spread_edges and stop_band_edges still equal their defaults while b2_summary/b5 results exist.

**R6 [minor] Sheet tells Nick to read IMU and battery-monitor lines at connect, but the runner never shows them** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/OPERATOR_SHEET.md:19)

- Scenario: B1 says to record the IMU and battery-monitor status, and the D3 imu_mode choice depends on it. Boot lines such as 'LSM6DSO not detected' go only to raw.log and events.jsonl (runner.py:232-233). The parser drops BATT segments (telemetry.py:175-176). 'status' prints joints and ages only (steps.py:108-122). Nick has no on-screen IMU/BATT reading unless he opens raw.log.
- Evidence: telemetry.py:175 `if toks[0] == "BATT": continue`; status() has no IMU or BATT output.
- Fix: Print the boot IMU/OLED/battery lines and the latest IMU sample (accel, gyro, valid) and BATT in 'status', or say on the sheet to read them from raw.log.

**R7 [minor] Sheet hand rule and CLI docstring say 'key h' / 'press h at any time', but h holds only as the first key of a line** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/OPERATOR_SHEET.md:37)

- Scenario: In the WindowsConsole, any key already typed (say a half-typed command, or a stray space during a long B5 or D2 run) makes a later 'h' ordinary text (console.py:65). Nick follows 'Send H (key h) before hands go near a leg' and nothing is sent. Esc works. stand_runner.py:9 says 'Press h at any time'. Sheet line 3 says 'After any H, the runner sends nothing until you type arm', but step commands (b2, b5, d1...) prompt for re-arm themselves and C1's 'ready' answer re-arms.
- Evidence: console.py:65 `if ch == "\x1b" or (ch in HOLD_KEYS and not self.buf)`.
- Fix: Sheet line 37 and stand_runner.py:9 say 'Esc' (h only on an empty line). Line 3 says 'until you answer a re-arm prompt (arm, a step's Arm?, or C1's ready)'.

**R8 [minor] D3 step sizing spaces heights evenly, so the last knee step can be shorter than B2's reliable knee step** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:602)

- Scenario: PLAN D3: 'Size the steps so each knee's planned travel ... is at least B2's reliable knee step.' d3_plan uses n = k_travel // step and equal height steps, but the posture map's knee travel per metre is not constant. With a reliable step of 41 (operator entry or custom B2 step) the steps are 43 and 40 edges; with 27 they are 29, 27, 26; with 20 they are 21, 21, 20, 19. A short last step may quiet-stop and fail the gate. With the default B2 steps (60/120/200) the plan is one 83-edge step, so normal use is unaffected.
- Evidence: Harness /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/requirements/d3_knee.py: 'step 41 k_travel 83 n 2 per-step knee travel [43, 40] min<step'.
- Fix: Choose the step heights by knee c (invert the posture map), or reduce n until min(per-step knee travel) >= step.

**R9 [minor] REPORT findings understate how the ramp lag drives the residual: a uniform 1 s lag on the down-ramp reaches 0.23, and 1.5 s exits the deadband** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/REPORT.md:125)

- Scenario: Finding 4 covers one hip lagging 80 edges, and Finding 5 notes the hips lag about 1 s (in connection with leg spread). Neither says that all joints lagging coherently on the 0.9134->0.80 ramp push the residual toward the deadband. Unloaded at ~1 s (B5) it peaks just under 0.25, so B5's ramp-exit stop-and-ask may not fire. Loaded and slower (D3, rods at 0.58 of sim speed or less) it exceeds 0.25, so D3's floor residual trigger will likely H mid-down-step. That is the entry into R1. A2's ramp sweep used only a one-step (0.1 s) lag.
- Evidence: Harness lag_res.py (joints at posture(h_lim + 0.08*lag), zero joint velocity): down lag 0.5 s -> 0.081, 1.0 s -> 0.233, 1.5 s -> 0.433; up-ramps stay at 0.068 or less.
- Fix: Add a finding for Nick: expect floor residual aborts on loaded down-steps when lag exceeds about 1 s. Read B5's ramp max residual against about 0.15, not just exits. Consider slower D3 ramps.

**R10 [minor] Re-home jog-back offer is gated on the stale estimate, so after a board reset a hip past 560 may get no offer (open item 19 understated)** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:631)

- Scenario: After a board reset the raw counts restart, so x = home - raw from the last C SEEK is arbitrary. The 'decide by eye' prompt appears only when that x is over 540. A femur visibly past 560 with a stale x of 540 or less gets no offer, and the runner has no menu jog. C SEEK then refuses that knee and the re-home stops. The sheet says 'If a hip may be past 560, the runner asks'. This is narrow, because floor hips normally stay at 534 or less.
- Evidence: runner.py:629-635 `if x is not None and x > 540: ... confirm(...)`.
- Fix: In home(), ask per hip whether its femur is visibly past level, whatever the estimate, when homes may be stale (any boot or SENS change since the last C SEEK).

**R11 [minor] Small gate and record gaps: D2 does not gate its run-phase rate; B3 records an operator H as a B3 gate FAIL; a Neutral stop skips the stroke cross-check** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/steps.py:727)

- Scenario: (a) PLAN D2's gate is 'as B4', which includes 'the loop keeps its rate'. d2 computes run_rate_hz but leaves it out of gate['pass'] (steps.py:726-727). (b) b3 catches Abort, which includes OperatorHold, and writes gate FAIL '-> D4' (steps.py:307-311), so a precautionary Esc reads as a link-timing failure for decision D4. (c) When start's Neutral stops on the stop band (runner.py:581), check_strokes_at_neutral (runner.py:584) never runs. After 'arm', B-steps proceed with S never cross-checked.
- Evidence: Lines cited.
- Fix: (a) Add rate_ok for the run phase. (b) except OperatorHold: record 'operator H', not FAIL. (c) Run the stroke check before the stop-band stop-and-ask, or require it before arm.

Verified correct:
- Start sequence order matches PLAN A1 and the brief: connect, SENS from 3 boards, VER, feet-clear confirm, C SEEK, CAL ROBOT DONE + SENS E, homes, second confirm, Neutral, menu (runner.py:603-613)
- Modes: shadow sends no T (send=False, commit=False); hold re-sends one fixed set every period (HoldTicker); run sends the net's T via the bridge
- H on every survivable exit path: quit, SIGTERM/SIGBREAK, Ctrl-C, unhandled exception (shutdown -> Link.close sends H first); SDK close() sends none, handled
- No motion command while disarmed: Link._require_armed for T, jog and C; every re-arm path has an operator prompt; the floor re-arm asks whether the table carries the body
- Esc hold key live at every prompt and in every mode via service(); drain_input discards typed-ahead input, though an Esc or h in it still holds; the hold-key change is justified, since 'shadow' and 'flhl' are not typeable otherwise
- Abort triggers: ERR any time; SENS leaving E; NaN position; boot/ROLE armed only after C SEEK; LEFT/RIGHT age 150 ms; pre-stall PWM>=60, <3 edges, 0.5 s; wrong-way moving and still; floor residual either sign on mu before send; leg spread; tilt only with live IMU; current log-only
- runner_settings.json: PLAN-fixed values equal PLAN (deadband 0.25, prestall 60/3/0.5, tilt 0.1, table 560, floor 337-594 = D6 397-534 +/-60, D1 sag 12, 26 kg, follower age 0.15); provisional defaults equal REPORT's table (front 0.5, loop extra 0.1, 10 Hz, 25 counts, stop band 20, margin 6, spread 60, table margin 20, knee range 83)
- Table envelope: commanded hip clamped to 560, measured >580 aborts (justified by the 12-19 edge coast band); floor band checked on commanded (bridge) and measured (monitor)
- Pinned inputs in obs.py: heights h-0.3 refreshed every 5 steps, velocity 0, mass 88.5 at column 206, tile flags (0,1), cams and yaws 0, history replicated on the first step, SIDE on the knees
- Bridge: columns 6-17 to FLHL..RRKL, hip T = counts/1069, knee T = 1 - c_sim/S per knee, finite check before the SDK; posture at 0.9134/0.80 gives hips 534.5/396.9 and knee c 389.5/306.5 (my harness)
- B2: one joint at a time, 60/120/200 down and back, operator cable confirm, lag/speed/current-by-PWM recorded, resume syntax 'b2 flhl 120' works
- B3: 5/10/20 Hz x 60 s, 150 ms age trigger armed, gaps/loop gaps/latency recorded, ERR or age abort = FAIL
- B5: 2-min closed-loop hold, ramps, H at the first 0.80 dwell before the inclinometer prompts, 3/5 deg tolerances, settled-row gate at 20 edges with no residual exits, ramp exits flagged for D3
- C1: posture 534/390 by T, H before the hand scale test, scale-before prompt, 4 J pushes 0.5 s then H, 3-try stillness rule, back-drive, flex/lift stop, loaded raw T step with breakaway PWM and a stop if none
- D1 gate: B2 stop band, 12-edge sag vs snapshot, EN 0 on all joints, mount flex; D2 5 min shadow + 10 min run with the D1 gate at the end; D3 mount look, table prompts, 26 kg check before any step
- Sheet commands and keys all exist in the menu (status, arm, stage, neutral, rehome, shadow, fixed, run, b2-d3, ?, quit); sheet firmware tree id 3aad4286... equals git rev-parse of HEAD, 0b2ccfe4 and 6cb51640 firmware/arduino
- Unit tests: 57 passed, 2 skipped in fwtest-venv (run here), matching REPORT
- A2 committed results: neutral max residual 0.022/0.019/0.020 at 0.80/0.85/0.9134, under 0.1; A3 results file shows 39/39 checks

Not checked:
- Real Windows behaviour: msvcrt Esc delivery, QuickEdit disable, console selection when stdin is not a tty, sha256sum and path commands on Windows
- A3 rehearsal not re-run (host reruns it); B3/B4/B5/D1/D2/D3 step tools are not exercised end to end by A3, and I traced them by reading plus two fake-link harnesses only
- A2 not re-run in either venv (its script writes into the tree); took the committed results
- Whether FRONT actually resets on the SDK's DTR-low open on Windows (premise of R2's likelihood)
- Firmware timing of the pre-stall vs ERR STALL race and real follower gap distributions
- Exact obs column layout against observations.py and smoke_capture (other reviewers' lens)

### netpath (claude-fable-5-2; verifier none: minors only)

**N1 [minor] History push zeroes columns 6-7, but the omni env keeps them (no effect at the pinned zeros)** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/obs.py:177)

- Scenario: Someone sets Pins.commands with a non-zero facing error (a later sweep, or a heading input). The runner's history frames then carry 0 in columns 6-7 where the env carries the facing error, so the row leaves the training layout. Today the facing pins are 0, so no column changes and nothing different goes on the wire.
- Evidence: The omni term sets ZERO_STEERING_HISTORY = False (crab_hex_omni_task/mdp/crab_hex_omni_observations.py:227); obs.py:7 and :177 follow the forward-task class instead. My harness (/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/netpath/obs_diff.py) rebuilt all 570 capture stand rows through ObsBuilder, 10 history frames each. Every non-pinned column matched exactly except history columns 6-7 (max diff 0.6); the capture's history holds non-zero values there. tests/unit/test_stand_runner_obs.py:70-80 asserts the wrong (forward-task) behaviour. Impact is nil for model_1500: a +0.1 perturbation of the whole history window moved hip/knee outputs by 0.0000.
- Fix: Delete obs.py:177 (or make it a Pins flag, default off), correct the docstring at obs.py:7, and change the unit test to expect columns 6-7 kept.

**N2 [minor] A3 check rehome_after_stall passes without any stall; re-home from a lost home is never rehearsed** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/a3/rehearse.py:411)

- Scenario: On the robot a floor stall (ERR STALL, SENS x, NaN pos) is followed by 'rehome' at 34 in. In A3's main session the blocked ramp ended on the runner's own pre-stall H, so no home was lost and 'rehome' started from twelve joints already at E. The check only reads the last SENS FRONT line for 'FLHL:E', which was true before the re-home. The one session with real stalls (knee_breakaway75, six knees lost) quits without re-homing.
- Evidence: runner/results/a3_rehearsal.json: main ramped_blocked_first = 'pre_stall', err_stall_lines = [], step_target_pre_stall_before_firmware_stall shows SENS FLHL:E. rehearse.py:404-411 sends 'rehome' and checks only '"FLHL:E" in sens'. rehearse.py:585-600 (knee_breakaway75) ends with s.quit(). REPORT's table lists 'Re-home after the stalls: pass'.
- Fix: In knee_breakaway75, after the ERR STALL abort, send 'rehome' and assert a SENS line with KL:x before it, a 'homed' event and SENS E on all six knees after it, and Neutral reached. Alternatively force a real firmware stall in the main session before its rehome.

**N3 [minor] Two A3 checks pass on any abort** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/a3/rehearse.py:401)

- Scenario: ramped_blocked_joint_aborts (line 401) passes on any ABORT or STOP AND ASK plus any H after t0. floor_lagging_hip_aborts (line 429) uses rule='ABORT', which matches every abort line. A telemetry-age or loop-stall abort would pass both, and both count toward the 39/39. The first passed even though PLAN's expected order (ERR STALL first) did not occur.
- Evidence: rehearse.py:394-402 and :429-432. The committed result records first='pre_stall' against expected 'ERR STALL first (PLAN)' with pass=true.
- Fix: Assert the rule set explicitly: {'pre_stall','err_line'} for the ramped block and {'residual','leg_spread'} for the lagging hip. Or move both out of the pass count into an informational block.

**N4 [minor] One 'deadband' setting drives both the net's action deadband and the floor trigger, and is not checked against the checkpoint's trained value** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:119)

- Scenario: The operator edits 'deadband' in runner_settings.json to tighten the floor residual trigger (A3's residual session does exactly this, with 0.015). StandNet then runs stand_action with that value, so on the table (B4/B5, 'run') residuals between the new value and 0.25 are executed, which training always zeroed. Examples: FLHL 0.041 at rest, about 7 counts; up to about 0.17 on ramps, about 30 counts. Raising it instead drops residuals the net was trained to apply and loosens the floor trigger. Nothing refuses either edit.
- Evidence: runner.py:119 passes settings.deadband to StandNet; runner.py:400 and :439 and monitor.py:245 reuse it; netpath.py:181 only range-checks via check_deadband. model_1500.pt infos carry sh_dagger.clip.residual_deadband = 0.25 (read with scratch/netpath/ck.py), and sh_core has recorded_trained_deadband / deadband_parity for this comparison. The setting is not in PROVISIONAL, and REPORT calls 0.25 'fixed by PLAN'.
- Fix: Add a separate floor_residual_trigger setting (default 0.25, must be <= deadband) for monitor.net_output and the tickers' exit count. In StandNet.__init__, refuse to start when deadband differs from ck['infos']['sh_dagger']['clip']['residual_deadband'].

**N5 [minor] No numeric self-check of the net path on the laptop; only the checkpoint is hash-pinned** (parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner/snr/runner.py:395)

- Scenario: The laptop tree differs from 0130a4b9 in sh_kin.py, crab_hex_dimensions.py or sh_core.py (a dirty tree, or a later merge carrying a new leg refit), or the laptop's torch build misbehaves. The posture map at 0.80 m or the residual then differs from the desktop-verified values, and nothing refuses. The first evidence would be B5's inclinometer prompt, after the joints have already moved. Neutral itself cannot be wrong: q(0.9134) = 0 is mid-stroke by construction, T 0.500 and 1 - 389.5/S. I found no actual divergence; this is a hardening gap.
- Evidence: warm_up (runner.py:395-413) runs three forwards on a synthetic Neutral row and only times them. a2_port_check.py:31-32 hard-codes the desktop RUNS path and calls golden() first (line 194), so A2's neutral rows cannot run on the laptop. layout.REQUIRED_FILES checks existence only. netpath verifies sha256 for the checkpoint alone.
- Fix: At start, assert the bridge's counts for stand_action(0, 0.80) are 396.9 / 306.5 within 0.5, and that the warm-up row's largest hip/knee residual is 0.0198 within 0.002 (A2's value). Record git HEAD in the 'start' event. Add a --no-golden flag to a2_port_check.py so the neutral rows can run on the laptop.

Verified correct:
- Row layout: 89 frame | 108 heights | 9 priv_explicit | 53 priv_latent | 10x89 history (oldest first, raw, frames before this step). Checked against the env code and by rebuilding all 570 capture stand rows with ObsBuilder: every non-pinned column of the current frame and of all 10 history frames matches exactly, except history columns 6-7 (N1).
- Hip-yaw sits at 17+2i and cam at 18+2i (capture ranges +-0.45 vs +-2 rad). The CARD's table is wrong and layout.py is right. Both pinned at 0 equals the env default, and cam 0 goes with yaw 0 on the training manifold.
- Pins match the env encoding: heights = root z - ground - 0.3 clipped to +-1 (capture median offset +0.002 from h_lim - 0.3); body velocity x2 at 13-14 and 197-199; mass in raw kg at 206 (capture 87.5-89.5); tile (0,1) = flat (col 11 not-flat, col 12 flat); columns 15/16 = 0 in the frame and history.
- COM, friction and the first five stiffness ratios (207-215) are overwritten by the estimator, and 216-256 are not read with hist_encoding=True: perturbing either changes the output by exactly 0. The 48-value tail equals the capture's single unique row.
- Last action = the previous step's executed a_stand (env action_history_buf[:, -1], q + residual, cams clamped +-1); the env applies it with a one-step delay, as the runner assumes. The estimator reads it unmasked at 65-74.
- Env default joint positions equal sh_kin's: hips -0.0289456 = TH0, knees +-0.1967526 = +-TK0 (env.yaml of SH_HW1124_FT_s19).
- stand_net_input on a runner row changes only column 15 (to (h-0.9134)/0.4), 65-82, 207-215 and columns 65-88 of each 89-wide history frame; 83-88 already hold -0.5. The estimator's output on runner rows (friction estimate 2.1) lies inside the capture's range (p1 0.8, p99 3.2).
- netpath: sha256 is compared before torch.load, an empty sha refuses, and the load is strict. The agent JSON equals agent.yaml (sha and content), and smoke3's agent.yaml is identical apart from the seed. priv_cols = (207, 216, 75, 10).
- Forward = sh_core.stand_net_input(mask=1) -> act_inference(hist_encoding=True) -> stand_action(deadband 0.25). I reproduced the golden independently: cams 1.5e-5, hips/knees 4.3e-6, zero pattern equal on 570 rows. The golden fails as it should for mask=0, restoring=None, deadband 0 and hist_encoding=False.
- rsl_rl shim: outputs are bitwise identical to the real rsl_rl on torch 2.7, and within 9.5e-7 between torch 2.7 and 2.15.
- model_1500 neutral residuals reproduced with my own mirror of net_step: 0.0220 / 0.0193 / 0.0198 at 0.80 / 0.85 / 0.9134 m. The history window has zero influence on hip/knee outputs. Stale heights (up to 4 cm at 10 Hz with the 5-step refresh) move the residual by 0.02 at most.
- Posture points recomputed from sh_kin.q and the dims fit, not the runner: 0.9134 m gives hips 534.50 and knee c 389.50 (interior 78.73 deg); 0.80 m gives 396.94 and 306.54 (68.35 deg), q = (-0.7974, +0.7242). The runner's bridge gives the same, and policy knee columns alternate by SIDE.
- hw_hip_deg and hw_knee_interior_deg invert sh_kin's linkage to 1e-13 deg over the full strokes; the strokes are 1069.0 and 779.0 counts.
- T mapping: hips counts/1069, knees 1 - c_sim/S, SDK '%.3f', firmware target = minStop + (long)(v*range) with clamps 8..1059 and c in [25, S-8] (actuator_manager.h:321-335; constants 8/10/25). Wire values 0.500 / 0.491-0.514 and 0.371 / 0.599-0.617 land within -0.94..+0.5 counts of the oracle.
- bridge.fw_target equals a float32 emulation of the firmware for every hip T and all but 30 of 81,081 knee (S, T) pairs; those differ by 1 count and affect only the monitor's mirror.
- Telemetry pos to counts (hip pos x 1069, knee S(1-pos)) matches firmware getPos and the hall frame x = home - raw. Readback error is about 1 count from the 3-decimal pos.
- The real Runner.net_step, driven on synthetic telemetry lines through a fake link (scratch/netpath/e2e.py), put the oracle's T lines on the wire and built the expected row at both heights.
- A3's committed at-rest residual (FLHL 0.041, MLHL -0.024, RLHL 0.03) is reproduced by my mirror with every joint 19 edges short, so the real runner path and A2's twin agree.
- Gates are not self-referential: A2's golden compares against the trainer's stored actions_trainer, and A3's oracle is hard-coded P3 numbers with its own firmware arithmetic. bridge_oracle, obs_readback (SIDE signs at 0.80 m), the residual session and the named-rule abort cases can all fail.
- Runtime third-party imports, traced in fwtest-venv through the net path, link and SDK: torch (with its own typing_extensions), numpy and pyserial only. The two data files read with the locale encoding are pure ASCII.
- model_1500.pt's pickle references only torch and collections, with CPU storages, so load_strict's torch.load without map_location works on CPU-only torch. A forward takes 0.3 ms on CPU.
- Laptop paths: the default ckpt_path is the desktop path, so without --ckpt the runner fails in sha256_file (FileNotFoundError) before any port is opened. A wrong file fails the sha check. The agent JSON and settings resolve relative to the runner folder.
- Trainer code since the training commit 22bd8a51: only the H_SETTLED source, the restore timeout and table helpers changed. The q-map and forward are unchanged, and the run trained with deadband 0.25, mask 1, range 0.602-1.289.
- Monte Carlo on resting pose errors, all 12 joints at once: uniform +-20 edges gives a max residual of 0.135, +-32 gives 0.19 with no exits, and +-45 gives 0.6 % exits. A2's sweep moves only one joint at a time.

Not checked:
- I did not run A3 (rehearse.py) or the unit tests; the A3 JSON was read as committed, and A2's numbers were reproduced independently.
- Whether libkrabby_host.so was built from this tree's firmware/arduino source.
- Windows behaviour: the msvcrt console, COM6, and the laptop's torch/numpy versions and numerics.
- The front/middle/rear leg-name to env joint-index mapping: the capture confirms only the left/right alternation. I relied on the restance/sh_kin LEGS order and alphabetical joint names; B2's leg check covers it on the robot.
- The live-IMU path's mount axes and sign conventions against the sim's roll/pitch; only units (rad/s, m/s^2) and formulas were checked.
- AVR strtod and float rounding where v*range is an exact integer (a possible 1-count difference).
- Firmware serial timing with 134-byte T lines at 10 Hz (RX buffer, forwarding blocks); that is B3's measurement.
- Behaviour with net_hz below about 4 Hz, where the 25-count change limit would throttle hips more than knees on a ramp.
- Real ramps: +80 edges of lag on all six hips puts the residual at 0.251, and the T loop needs 60-80 edges of error to break away, so a D3 down-ramp may trip the floor residual trigger. This is PLAN/B5 territory and was not checked on hardware.

### claims (claude-sonnet-5-5): 135 claims checked

- [minor] The A3 table quotes 31 T in 3 s for the hold re-send check. (runner/REPORT.md:89). Source runner/results/a3_rehearsal.json sessions.main.checks.hold_resends_fixed_targets.n_T: 30. The 31 is from the superseded 38/38 run (b2e26e04).
- [minor] Operator H in run mode: H on the wire after 10 ms. (runner/REPORT.md:90). Source a3_rehearsal.json main.checks.operator_h.h_on_wire_s: 0.008 (latency_s 0.016). The 10 ms is from the old run.
- [minor] ERR / boot banner / ROLE / SENS E->x / NaN: H on the wire after 13-55 ms. (runner/REPORT.md:91). Source a3_rehearsal.json h_on_wire_s for rule_err_line, rule_boot_banner, rule_role_line, rule_sens_left_E, rule_nan_position: 0.014, 0.015, 0.014, 0.016, 0.043, so 14-43 ms. The 13-55 range is from the old run.
- [minor] Hand-off: 'H reached the wire within 6-55 ms for line-triggered rules'. (hand-off summary). Source a3_rehearsal.json h_on_wire_s: No value is 6 ms. The operator H is 8 ms. The line rules are 14-43 ms (tilt 35, table envelope 53, so at most 53 ms). The range does not match either the final or the old run.
- [minor] LEFT telemetry silenced: telemetry_age at 153 ms; H after 124 ms. (runner/REPORT.md:93). Source a3_rehearsal.json main.checks.rule_follower_age.line: 'telemetry_age: LEFT 150 ms old (limit 150)'. H on the wire at 0.124 s matches. The 153 is from the old run.
- [minor] SIGSTOP for 0.35 s gives loop_stall 353 ms on resume. (runner/REPORT.md:94). Source a3_rehearsal.json main.checks.rule_loop_stall.line: '351 ms between runner loop passes (limit 200 ms)'. The 353 and the old wording 'without a runner loop pass' are from the old run.
- [minor] Hip driven backwards: wrong_way error 79 > planned 50 + 20 + 6. (runner/REPORT.md:95). Source a3_rehearsal.json main.checks.rule_wrong_way.line: 'FLHL error 81 > planned travel 50 + stop band 20 + margin 6'.
- [minor] Blocked hip on a step target is 'B2's 120-edge step'; pre_stall at 0.69 s. (runner/REPORT.md:97 (also the comment at a3/rehearse.py:376)). Source a3_rehearsal.json main.rule_pre_stall_step_target (latency 0.699 s, h_on_wire 0.693 s) and main.b2_blocked_quiet_stop_prompts: The abort came 0.7 s after 'b2 FLHL' was sent, with 0 prompts seen on the way. So it fired on the first (60-edge) step, not the 120-edge step. A 60-edge step with the hip resting about 0.5 edge off Neutral gives PWM 60, exactly the threshold. The comment that the 60-edge step quiet-stops and prompts did not happen. The 120-edge step is not what was exercised.
- [minor] C1 timed jogs: H after 0.50 / 0.51 / 0.50 / 0.50 s for 80 / 100 / 128 / 150; the loaded T step broke away at PWM -62. (runner/REPORT.md:101). Source a3_rehearsal.json main.checks.c1_timed_jogs.jogs and c1_loaded_step_breaks_away.loaded.pwm_at_breakaway: The 0.51 s is on the 128 jog (80: 0.5, 100: 0.5, 128: 0.51, 150: 0.5). The breakaway PWM is -61 in both the final and the old JSON, never -62.
- [minor] Leg spread (floor, threshold 30): leg_spread 33 > 30. (runner/REPORT.md:104). Source a3_rehearsal.json leg_spread.checks.rule_leg_spread_floor.line: 'RLHL 31 edges ahead of FLHL (limit 30)'. The 33 (and RRHL) are from the old run.
- [minor] Knees with a 75-PWM breakaway: all six ERR STALL at 1.6 s. (runner/REPORT.md:108). Source a3_rehearsal.json knee_breakaway75.checks.knee_ramp_stall_breakaway75.after_s: 1.65 (the old run was 1.62). Rounds to 1.7, not 1.6.
- [minor] In the main session the shared-EN-pin fallback happened on 964 joint-ticks. (runner/REPORT.md:115). Source a3_rehearsal.json sessions.main.plant_fallbacks: 1041. The 964 is from the old run.
- [minor] The cam outputs at neutral are under 0.012 in magnitude. (runner/REPORT.md:51). Source results/a2_*.json neutral.rows['0.85'].cams: At 0.85 m cam 2 is -0.0124 (identical in both venvs). Others: 0.8 m max 0.0116, 0.9134 m max 0.0107.
- [minor] The observation choices (including joint velocity by finite differences) move the net output by at most 6e-5. Also hand-off: 'joint velocities, last-action cams, action delay, history column 15 ... at most 6e-5'. (runner/REPORT.md:68-70 and hand-off summary). Source my harness scratch/claims/choices2.py (the A2 ramp 0.9134 -> 0.80 -> 0.9134, joints one step behind): joint_vel=fd moves raw mu by up to 0.0144 (a_stand by 0.0063), about 240x the quoted bound. The A2 JSON ramp_max 0.0345 -> 0.0369 agrees with it. The 6e-5 holds only for the other three: last-action cams 1.15e-5 (claim 1.2e-5 ok), action delay 5.77e-5 (claim 5.7e-5, rounds to 5.8e-5), column 15 9.5e-7 (claim 1.3e-6 is an upper bound). REPORT.md:155 correctly says 0.002 for velocities. None of these output deltas are stored in results/a2_*.json.
- [minor] A3 gate: 'every abort rule fired'. Also REPORT.md:192 says unit tests cover 'every monitor rule'. (runner/REPORT.md:10 and :192; hand-off summary). Source results/a3_rehearsal.json check list; tests/unit/test_stand_runner_monitor.py; snr/monitor.py, snr/runner.py: A3 never fires: FRONT telemetry age (front_age_s), imu_lost, UNKWN-role telemetry, the measured-hip floor envelope (only the commanded one fires, as 'bridge'), a RIGHT-only age, or link_lost. Unit tests cover front_age, UNKWN (via the boot-line parametrisation) and the floor measured band, but nothing in tests or A3 references imu_lost (the Monitor.periodic branch, monitor.py:298).
- [minor] Added triggers 'both marked provisional': FRONT telemetry age and UNKWN-role telemetry. Hand-off: 'two provisional triggers added'. (runner/REPORT.md:132-134; snr/monitor.py:10). Source snr/config.py PROVISIONAL and config/runner_settings.json 'provisional': Only front_age_s is listed as provisional. UNKWN has no setting. The code adds at least two more triggers that the 'Added triggers' bullet omits (imu_lost, link_lost, runner.py:234); imu_lost appears only in the review table (finding 13).
- [minor] All 8 major review findings are 'fixed and re-tested' (REPORT.md:15); hand-off: 'covered by new tests or A3 checks'. (runner/REPORT.md:15 and the review table :207-214; hand-off summary). Source tests/unit/test_stand_runner_runtime.py (9 tests) and a3/rehearse.py scenarios: Majors 4 (typed-ahead), 10 (exceptions / bad args), 3 (A3 rehearse) and the refusal half of 5 have tests. Nothing in the tests or A3 runs B3, B4, B5, D1, D2 or D3 beyond their refusal paths, and B2 runs only once on a blocked joint that aborts. So major 7 (B5 settled-gate window and counted exits), major 8 (B2 resume), major 9 (B2 stop-band filter), the B5 'complete' flag and major 6 (monotonic timers) have no test or A3 check. The B5, D1-D3 gate code has never been executed in a harness.
- [minor] A3 exits: 'unhandled exception: H sent'. (runner/REPORT.md:106; a3/rehearse.py:558; a3/drive_runner.py). Source a3/drive_runner.py (--crash-after-start) versus stand_runner.py / Runner.main: The exception case runs the harness's own try/finally around runner.start() and calls runner.shutdown() there. It does not run Runner.main's finally. The check would pass even if Runner.main lacked its finally. Runner.main does contain it, so the claim is true by reading, but A3 does not demonstrate it for the real entry point.
- [minor] No command starts with h; home is now rehome, hold mode is fixed, help is ?. The CLI says 'Press h at any time (any prompt, any mode) for Hold All'. (runner/OPERATOR_SHEET.md:3; REPORT.md:142; stand_runner.py:9; snr/runner.py:668; snr/steps.py (aliases)). Source snr/runner.py:668 and snr/steps.py (menu aliases home / hold / help); snr/console.py WindowsConsole.poll: The menu still accepts the aliases home, hold and help. After a failed start the runner prints "Use the menu ('home', 'arm', 'quit')" (runner.py:668), which on the Windows console cannot be typed because an h as the first key is Hold All. stand_runner.py's docstring still says h works anywhere, but only Esc, or h as the first key of a line, does.
- [minor] Re-home: 'If a hip may be past 560, the runner asks whether its femur is visibly past level and offers to jog it back toward 540'. (runner/OPERATOR_SHEET.md:52). Source snr/runner.py:631: The prompt triggers when the stale home-based estimate is above 540 (x > 540), not 560. The prompt text says '~560'.

Unit-test count: isaac_venv: 59 passed (ran the five files with the masked wrapper). fwtest-venv: 57 passed, 2 skipped (yaml missing: test_stand_runner_net.py:31; no real rsl_rl: test_stand_runner_net.py:47). This matches the claim. Static count: 51 test functions (bridge 7, monitor 20, net 6, obs 9, runtime 9) plus 8 extra parametrisations (bridge ORACLE has 2 cases, the monitor boot-line parametrisation has 8) gives 59. Other skip conditions (smoke_capture.pt, model_1500.pt or agent.yaml absent) did not trigger here.

Notes: Verdict: no blocker or major claim mismatches. Every threshold, command, sha256, stroke range, gate value and A2 number that Nick or the laptop would act on matches its source. The mismatches are all minor, and most come from one cause: REPORT.md's A3 table was written from the earlier 38/38 run (commit b2e26e04), but the committed results/a3_rehearsal.json (0130a4b9, 39/39, 316.2 s) is from the final run. I confirmed this by diffing against the old JSON: 31 T, 153 ms, 353 ms, 79, 33 edges, 964 fallbacks, the 10 ms operator H and the 13-55 ms range all match the OLD file. Two numbers in that table (C1 PWM -62, C1 jog 0.51 s on the 100 level) match neither run.

Verified and correct:
- A2: golden 570 rows, cam 1.51e-5 / 1.53e-5, hip-knee 4.29e-6 / 4.77e-6, 6484 zeroed. Neutral residuals 0.0220 / 0.0193 / 0.0198. Every sweep number (mass exits at 20 and 0, 159 kg 0.239, 60 kg 0.157, height bias 0.165, pose errors 0.174 / 0.118, velocity, IMU, tile flags, ramp choices 0.0345 / 0.0369). The host reran A2 in the worktree and only the 'seconds' field changed.
- A3: 39 of 39 checks over 8 sessions. Bridge-versus-oracle residuals (-0.9 / +0.5 and -0.5 / +0.5). Obs readback values. t_after_h = 0 everywhere. SIGKILL 485.9 -> 438.3 against target 419. Strokes (765, 785, 801, 770, 790, 780). libkrabby_host.so sha256 begins e0a3e83a. Plant: 60-PWM breakaway, 2x hip speed, 4x speed during C SEEK.
- Constants: config/runner_settings.json equals the Settings defaults, and its provisional block equals PROVISIONAL. The 745-825 / 765-801 stroke ranges, 337-594 floor band, 560 + 20 measured abort and 560 clamp, 83, 26 kg, 12-edge sag, B5 3 / 5 degrees, and the 20 / 60 / 6 thresholds all match.
- Sources: FRONT gaps p99 218 ms, max 391 ms (recomputed from the 31 traces). model_1500 sha256 57d8e8bb...9816. agent.yaml sha256 0a183e1b... matches the pin. Firmware tree 3aad4286... at HEAD, 6cb51640 and 0b2ccfe4. Rev 3 hex sha256 d1d33cea...7c21. The VER line format. CAL_HIP_ANY_KNEE_EDGES = 560. AUDIT items 14, 15, 18, 23 and 24 are cited correctly. PLAN.md and AUDIT.md are byte-identical to the originals. Tree 5eb2fafe is at 4720039f. The cams-at-18+2i layout matches sh_dagger_core CAM_COLS.
- Reproduced with my own harness (scratch/claims/choices2.py): cams-zero 1.15e-5, action-delay 5.77e-5, column-15 9.5e-7. At 0.9134 m a single FLHL offset of 80 edges gives residual 0.266 and 70 gives 0.22, so 'about 80' is right there; at 0.80 m it takes about 100 edges (0.241).

Not verifiable from committed material:
- REPORT finding 3's 'margin about 0.1 s'.
- Finding 1's 'a hip resting 24 edges short' (results show about 19).
- Finding 4's '~80-edge lag' during a ramp (supported only at 0.9134 m, see above).

I did not run A3.

### mutation (claude-sonnet-5-5): restored_clean=True

| id | unit | A3 | where | before | after | why it matters |
|---|---|---|---|---|---|---|
| M01 | killed | not_run | monitor.py:80 | `if ev.kind == "err":` | `if ev.kind == "err" and self.armed:` | An ERR STALL or ERR HOME arriving while disarmed would be silently ignored. |
| M02 | survived | not_run | monitor.py:83 | `if name in L.HIPS_KNEES and new != "E":` | `if name in L.HIPS and new != "E":` | A knee losing its home (SENS code leaves E) would not abort. The firmware refuses T for that joint, but the runner would keep running the other joints. |
| M03 | killed | not_run | monitor.py:100 | `if not math.isfinite(jr.pos):` | `if math.isinf(jr.pos):` | A NaN position (home lost) would no longer abort. |
| M04 | killed | not_run | monitor.py:86 | `elif ev.kind == "boot" and self.boot_armed:` | `elif ev.kind == "boot" and self.armed:` | A board reset while disarmed after an abort would go unflagged. |
| M05 | killed | not_run | monitor.py:110 | `if gap > period_s + self.s.loop_stall_extra_s:` | `if gap > period_s + 3 * self.s.loop_stall_extra_s:` | A slow laptop could stall 400 ms between commands before H goes out. |
| M06 | killed | not_run | monitor.py:121 | `for role in ("LEFT", "RIGHT"):` | `for role in ("LEFT",):` | A dead RIGHT follower would go unnoticed. |
| M07 | survived | killed | monitor.py:155 | `if abs(pwm) >= s.prestall_pwm:` | `if pwm >= s.prestall_pwm:` | A blocked joint driving in the retract direction would not trip pre_stall and would reach the firmware's ERR STALL, which loses the home. A3 killed it: pre_stall replaced by err_line ERR STALL FLHL, so 3 checks failed. |
| M08 | killed | not_run | monitor.py:189 | `if e > s.stop_band_edges and e > tr.e_min + s.wrong_way_margin_edges:` | `if e > s.stop_band_edges and e > tr.e_min + 10 * s.wrong_way_margin_edges:` | A joint drifting away from a held target would be tolerated 10x longer. |
| M09 | killed | not_run | monitor.py:204 | `if self.stage == "floor" and not s.floor_hip_band[0] <= m <= s.floor_hip_band[1]:` | `if self.stage == "floor" and not m <= s.floor_hip_band[1]:` | A hip squatting below 337 counts on the floor would not abort. |
| M10 | survived | not_run | monitor.py:220 | `sign = 1.0 if d >= 0 else -1.0` | `sign = 1.0` | Near-equivalent when all hips move the same way (the spread is unchanged), as in the A3 0.9134 to 0.80 ramp. When one leg goes up and another down, the spread is overstated and false aborts result, or a real lag is masked. Low risk. |
| M11 | survived | not_run | monitor.py:236 | `if max(abs(roll), abs(pitch)) > self.s.tilt_rad:` | `if abs(roll) > self.s.tilt_rad:` | With a live IMU on the floor, fore-aft tipping would not abort. D3 is the only step that uses it. |
| M12 | killed | not_run | monitor.py:245 | `if abs(v) >= self.s.deadband]` | `if v >= self.s.deadband]` | Negative residuals (a knee pushed the wrong way) would be sent. |
| M13 | survived | not_run | monitor.py:137 | `if imu is None or not imu.valid or now - imu.t > self.s.imu_max_age_s:` | `if imu is None or not imu.valid:` | With imu_mode=live, a frozen IMU feed would keep passing the last good tilt reading and the tilt rule would look armed but be blind. |
| M14 | killed | not_run | runner.py:326 | `if self.stage == "floor":             self.require("FLOOR: is the table raised until it carries the body?",` | `if self.stage == "never":             self.require("FLOOR: is the table raised until it carries the body?",` | Re-arm on the floor would send targets with no table under the body. |
| M15 | survived | not_run | runner.py:328 | `bad = [n for n in L.HIPS_KNEES if self.state.sens.get(n) != "E"]` | `bad = [n for n in L.HIPS if self.state.sens.get(n) != "E"]` | Re-arm after a knee stall (home lost) would succeed if its pos is still finite; its position would be stale and the firmware would refuse its T. Partly covered by `missing`, which only checks for a finite pos. |
| M16 | survived | not_run | runner.py:173 | `            if key[0] == "hold":                 self.operator_hold()             stale.append(key[1])` | `            stale.append(key[1])` | An H keystroke buffered while the runner was not servicing (the SDK's 5 s connect sleep, a model load, a blocking call) is thrown away by the next prompt instead of sending H. The docstring promises 'an H in it still holds'. Narrow window, but the operator would believe H was sent. |
| M17 | survived | not_run | runner.py:196 | `if self.monitor.armed and not self.link.is_open:` | `if False and self.monitor.armed and not self.link.is_open:` | A closed port or dead SDK reader thread is not flagged on its own. telemetry_age fires within ~150 ms in practice, so this is mostly redundant, but the TX failure path would only be seen as an exception. |
| M18 | survived | killed | runner.py:283 | `bo = self.bridge.to_t(desired, stage=self.stage, commit=send)` | `bo = self.bridge.to_t(desired, stage="table", commit=send)` | On the floor the commanded-hip abort outside 337-594 would be skipped and replaced by the table clamp at 560, so a commanded 334 counts goes out. A3 killed it: the abort came from the measured band instead of the 'bridge' rule, 27/29 pass. |
| M19 | survived | not_run | runner.py:240 | `if self.stage == "floor" and self.proc_pass:` | `if self.stage == "table" and self.proc_pass:` | After a floor abort, D2 could be re-entered with the old D1 pass without standing up again. arm() still asks the table question (link.armed is False after H), so the extra risk is limited to a stale sag snapshot. |
| M20 | survived | not_run | runner.py:336 | `        self.bridge.reset_limit(meas)         self.recorder.event("armed"` | `        self.bridge.reset_limit()         self.recorder.event("armed"` | On `run` from the menu after a re-arm, the first net step is not rate-limited (no last_sent entries), so the full jump from the measured pose to the net target goes out in one send. D2/D3 reset the limit themselves, so only the menu run/b-step paths are exposed. |
| M21 | killed | not_run | runner.py:376 | `        if not after_seek:             if not self.link.armed:                 self.arm(why="neutral")` | `        if after_seek:             if not self.link.armed:                 self.arm(why="neutral")` | Neutral from the menu would bypass the re-arm prompt and the floor table question. |
| M22 | survived | not_run | runner.py:205 | `now - tk.next_t > tk.period + self.s.loop_stall_extra_s and tk.n > 0` | `now - tk.next_t > tk.period + 20 * self.s.loop_stall_extra_s and tk.n > 0` | A tick delayed by a slow forward would be tolerated up to 2 s late. Loop_tick's gap rule would still catch a stalled loop, so partial redundancy, but the late-tick abort is dead code. |
| M23 | survived | not_run | runner.py:231 | `    def _hold(self, kind: str, detail) -> None:         self.ticker = None ` | `    def _hold(self, kind: str, detail) -> None: ` | Defence in depth only. If a future path called _hold without unwinding, the ticker would keep trying to send T (refused by the Disarmed check). |
| M24 | killed | not_run | steps.py:712 | `    if "d1" not in r.proc_pass:` | `    if False:` | D2 could run from a stale file. |
| M25 | killed | not_run | steps.py:88 | `                r._hold("internal_error", tb[-3000:])` | `                pass` | A crash in a step would leave the last T in force. |
| M26 | killed | not_run | bridge.py:107 | `if stage == "table" and k.endswith("HL") and x > self.table_hip_max:` | `if stage == "table" and k.endswith("HL") and x > self.table_hip_max + 100:` | A hip commanded to 660 on the table would be sent. |
| M27 | killed | not_run | bridge.py:115 | `x = prev + math.copysign(self.max_step_counts, d)` | `x = prev + self.max_step_counts` | A large downward jump would be limited to an upward step: motion the wrong way. |
| M28 | killed | not_run | bridge.py:86 | `self.kin.action_to_counts(vals[6 + i], vals[12 + i] * L.SIDE[i])` | `self.kin.action_to_counts(vals[6 + i], vals[12 + i])` | The right-side knees would be commanded mirrored. |
| M29 | killed | not_run | bridge.py:96 | `if k.endswith("HL") and not lo <= v <= hi}` | `if k.endswith("HL") and not v <= hi}` | A hip commanded below 337 on the floor would go out. |
| M30 | survived | not_run | bridge.py:82 | `if len(vals) != 18 or not all(math.isfinite(x) for x in vals):` | `if len(vals) != 18:` | Largely redundant: NaN propagates to the rod-target check and to_t's check. An Inf action could be clamped by the kinematics to a finite rail instead of aborting. |
| M31 | survived | not_run | telemetry.py:207 | `return math.inf if t is None else now - t` | `return 0.0 if t is None else now - t` | Near-equivalent on the real flow: arm() needs positions from all three boards first, so every board has been seen. Only matters if the monitor is armed another way. |
| M32 | survived | not_run | telemetry.py:222 | `if jr is None or not math.isfinite(jr.pos):                 missing.append(n)` | `if jr is None:                 missing.append(n)` | A NaN pos (home lost) is then treated as present by arm() and joint_state(), turning into NaN counts. Downstream the monitor nan_position rule and the bridge finite checks still abort once armed, but arm() would succeed. |
| M33 | killed | not_run | telemetry.py:236 | `if len(last) < frames or (since is not None and last[0][0] < since):` | `if len(last) < frames:` | Settle would pass on pre-command rows. |
| M34 | killed | not_run | telemetry.py:111 | `if s.startswith("ERR "):` | `if s.startswith("ERR: "):` | Firmware ERR lines would be missed. |
| M35 | survived | survived | link.py:138 | `            self.armed = False             self.sdk.send_command_joints_hold()` | `            self.sdk.send_command_joints_hold()` | After any abort, operator H or stop-and-ask, the runner's Link stays armed. run_mode and hold_mode only prompt to re-arm when `not link.armed`, so `run 30 0.80` after an abort sends T immediately, with monitor.armed False (no monitor rules) and without the re-arm or floor table question. This breaks the PLAN 'no T after H until re-arm' rule and is invisible to both the unit tests and A3. |
| M36 | survived | not_run | link.py:131 | `        try:             self.send_h()         finally:             self.sdk.close()` | `        try:             pass         finally:             self.sdk.close()` | Quit or Ctrl-C would leave the last T in force. The A3 exit sessions are the only check on this. |
| M37 | survived | not_run | link.py:148 | `or not 0.0 <= v <= 1.0}` | `}` | Redundant: the bridge clamps to [0,1] and the SDK clamps again. Only a bug upstream of the bridge could be hidden. |

Notes: 37 single-point mutants, each run against the 5 unit files (59 tests, baseline all pass); 19 killed by unit tests, 18 survived. Three of the worst survivors (M35, M18, M07) were then run through A3 (main session only, ~150-165 s each). A3 killed M18 and M07 and did NOT kill M35, so the H latch can break without any check noticing. wt_mut was restored with git checkout after every mutant; final `git status --porcelain` is empty, and no rehearse or drive_runner process is left running.

Paths: harness and logs are in /tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/scratch/mutation/ (spec.py, mut.py, run_all.py, a3run.py, unit_results.txt, a3_M35.log, a3_M18.log, a3_M07.log). Experiment dir under wt_mut: parkour/parkour_tasks/parkour_tasks/crab_hex_omni_task/experiments/2026-11-26_stand_net_robot_test/runner; file names in the mutant list are relative to it.

KEY FINDING (major, test gap). The unit runtime tests replace snr.link.Link with FakeLink, so nothing in link.py is unit-tested: M35, M36, M37 all survive. A3 does exercise the real Link, but its H-latch check (t_after_h == 0) only observes an idle menu after an abort. It never types `run` or `fixed` after an abort without `arm`. So M35 (Link.send_h no longer clears Link.armed) passed all 29 A3 checks. On the robot that mutant means: after any abort, operator H or stop-and-ask, `run 30 0.80` skips the arm prompt (run_mode only prompts when `not link.armed`) and T goes out with monitor.armed False, i.e. unmonitored motion with no re-arm and no floor table question. Same for `fixed`. Fix: add a unit test that wraps the real Link (or a TeeSerial/pty) and asserts `link.armed is False` after send_h. Also add an A3 case that sends `run 5` straight after an abort and expects the arm prompt.

Survivor analysis and the test that would catch each:
- M02: add a SENS test where a knee (FLKL:x) leaves E; only FLHL is tested today. Matters because a knee losing its home goes unreported by this rule, though ERR/nan rules may still catch it.
- M10, M31, M37: near-equivalent. M10: the sign is applied to every leg, so the spread is unchanged unless legs move in opposite directions (the net can ask for that). M31: a board never seen reads age 0 instead of inf, but arm() needs positions from all boards first. M37: the bridge and the SDK clamp already guarantee [0,1].
- M17 (link_lost rule dead) and M30 (initial finite check in desired_counts) are redundant defences: telemetry_age and the later non-finite checks still catch the real cases. Worth a test for the dead-port case. M23 (_hold not clearing the ticker) is also redundant, since every abort path unwinds through a wait/run_mode finally that clears the ticker.
- M32: positions() accepts NaN pos. Downstream catches exist (monitor nan_position, joint_state, bridge finite check), but arm() relies on `missing` and SENS together.
- M36: Link.close does not send H first. Shutdown H is not unit-tested against the real Link (FakeLink.close sends H itself). A3 exit_* sessions would catch it; not run here.
- M07, M11, M13, M15, M16, M19, M20, M22 all need new unit tests; the A3 results are in the mutants list.
