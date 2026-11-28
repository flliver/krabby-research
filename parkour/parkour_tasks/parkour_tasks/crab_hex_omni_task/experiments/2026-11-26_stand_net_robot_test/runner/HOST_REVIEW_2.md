# REQ run1: host verification of 0437a763 (round 2), and the round-3 fix list

Host (build host session), 2026-11-28. Branch `stand-net-robot-runner` at 0437a763. Verified in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/` (call it `$V`): `wt_r2` for the gates, `wt_r2_rev` for the reviewers, `wt_r2_mut` for mutation. Nothing was pushed and nothing in your worktree was touched.

## What reproduced

- **Your gates, all of them:**
  - unit tests 110 + 1 skip (isaac_venv) and 109 + 2 skip (fwtest-venv);
  - A2 PASS in both venvs, with your numbers;
  - A3 42/42 in 369.1 s at the 100 ms loop stall. The same 42 checks pass, the strokes are identical, and timings are within a few ms;
  - full `tests/unit`: the failure set equals base, 82 = 82, nothing new and nothing gone.
  - My counts were 23 failed, 7431 passed, 214 skipped and 59 errors. The skips differ from yours by machine state only: an Isaac training run is up now, and some untracked run files are missing.
- **Round-1 fixes (opus·high, item by item):** of 37 items, 31 are done, 5 partly done (below), and none is missing.
- **Round-1 harnesses (fable·high):** the S1-S6 and R2 hazards are gone.
- **The signal handler cannot split a line.** The link lock is an RLock and each command is one write. 400/400 real SIGINTs mid-stream left whole lines, with H last.
- **Mutation (sonnet·high, 39 mutants):**
  - M35 is killed by 7 tests, so the H latch is now pinned;
  - 16 of the 18 round-1 survivors fail their own `test_mNN`;
  - the 5 survivors are under M3 below.

Full findings, verdicts and harnesses:
- `$V/wf_r2_result.json`;
- `$V/scratch_r2/` (`fixcheck/`, `safety/`, `safety/new/`, `verify-fixes/`, `verify-safety/`, `mutation/`).

## Must fix before A4

Each of M1 and M2 was confirmed by an independent verifier with its own harness.

### M1. `arm()` re-arms after a dirty or unverified post-H watch on one "y" (S2, partly done)

- runner.py:437-439 is the only post-H gate that asks (`require`) instead of stopping. C1 push, jog-back and C SEEK all stop-and-ask.
- The verifier's harness (`$V/scratch_r2/verify-fixes/f1_arm_override/`):
  - case C: with MLHL still reporting EN 1 / PWM 150, "y" re-arms and 1 T reaches the wire;
  - case B2: the watch ends "not verified", then telemetry returns with the jog still running; "y" re-arms with no STILL DRIVEN line, and 9 T lines go out.
- FIXLIST round 2 said: "no next C1 push, jog-back step or re-arm until the watch is clean".
- **Fix:**
  - `arm()` raises Refused, sending nothing, while a watch is running (`self.post_h is not None`) or the last one ended dirty or unverified;
  - on dirty or unverified, it sends a fresh H and starts a new watch, and re-arms only after a new clean watch;
  - no override;
  - test the old "y" path: it must now refuse.
  - If telemetry never returns, the runner stays unable to arm, and that is intended: `seek` or a restart.

### M2. A Ctrl-C or Ctrl-Break H can deadlock on the recorder lock

- recorder.py:34 is a plain `threading.Lock`, held around every write and fsync (raw, event, step, flush).
- The signal handler runs in the main thread, possibly inside one of those blocks. Its path is `emergency_h` → `send_h` → `TeeSerial.write` → `_on_tx` → `recorder.raw`, and that blocks for ever on the lock its own interrupted frame holds.
- Exactly one H is on the wire, and then the process hangs holding `Link._lock`. These are lost:
  - H #2 and #3;
  - the post-H watch;
  - `J<joint> 0`;
  - close's H x3 and drain;
  - the session save.
- On Windows a blocked acquire can't be interrupted. The console-close thread then blocks on `Link._lock`.
- The verifier forced it 20/20. The natural odds are about 0.026 % per Ctrl-C at 10 Hz, plus the fsync window inside every `_hold`.
- REPORT.md:177 ("The link lock is reentrant, so this can't deadlock") is wrong.
- Your tests can't see it: the safety tests build the Link with a plain Lock and call `emergency_h` directly, and A3 signals only at the idle menu.
- **Fix:**
  - the emergency path (signal handlers, the console-close handler, `emergency_h`) writes `Link.H_BYTES` straight to the underlying port and never touches the recorder. Record that H afterwards, outside the handler;
  - make every Recorder acquire timed (for example 50 ms). On a timeout, drop the row and count it in the session's drop count, shown in `status` and the end event. No H path may ever block on the recorder;
  - add a test with the production RLock and a real `signal.raise_signal(SIGINT)`, while the test thread holds the recorder lock, and another during `send_t`. Each must leave H on the wire and return within 1 s. Use a timeout so a regression fails rather than hangs;
  - correct REPORT.md:177.

### M3. Close the five mutation survivors, and make the hangs fail fast

- **N16:** `Link.close()` with no drain fails nothing, and A3's PTY keeps the bytes, so A3 can't see it either. Add a call-order test: the third H, then drain, then `sdk.close()`.
- **N03:** removing the post-H watch's 150 ms grace fails nothing in either direction. Add two tests:
  - a driven frame stamped inside (t0, t0 + 0.15), followed by clean frames, must end clean with no STILL DRIVEN;
  - a watch whose only post-H frame is inside the grace must stay unverified.
- **N08:** `refuse_floor_move` with `if far` in place of `if far or missing`. At floor stage, with one joint's position NaN or one board unseen, `neutral`, `d1`, `fixed`, `run` and `d3` must each refuse and send no T.
- **N10:** `arm()` without the boards precondition. Parametrize the R2 test over homed, boards, version and hold_key, each false in turn: Refused, with no prompt asked.
- **M30:** extend `test_m30` with NaN/inf at index 0-5, so the first finite check is pinned by itself. Low priority; it is near-equivalent today.
- **M16, N09, N11** are killed only by a test that waits for ever at a prompt. Give those tests a watchdog thread that answers or holds after 2 s, so a mutant fails instead of hanging the gate. Don't install pytest-timeout.

## Same round: cheap fixes near the safety rules

Do each if it stays small. Any you skip goes to REPORT.md's open list, with the reason.

- **C1, the HOST-1 analogue at the table stage** (safety F2).
  - Today, with a measured hip at 561-580, `neutral`, `fixed`, `b2`, `run` and the C1 pose send that leg's knee. Above 580, only the envelope abort's ordering saves it.
  - Add an explicit refusal (nothing sent): at table stage, no T set that contains a knee while that leg's measured hip is above 560. Offer hips-first instead: a hip-only T or the supervised jog-back.
  - Pin it with a test.
  - Leave the floor stage alone this round. PLAN D6's band reaches 594, and fw3 decides the firmware's own rule (see the fw3 section below).
- **C2, the H repeats wait behind fsync** (F3). `_hold` sends H #1, then fsyncs three files and unwinds through each step's finally blocks before the service loop sends #2 and #3. With a 250 ms fsync they left at 0, 0.265 and 0.265 s. Send the repeats before any file work, or flush without fsync in `_hold`.
- **C3, a clean watch means "not driven", not "H took effect"** (F4). Call `wait_post_h()`, and stop if it is dirty:
  - before B5's hands-on prompt (steps.py:529-533);
  - at the end of `c1_loaded_step` (steps.py:724).
  - Say on the sheet that the watch cannot prove H on a joint already at rest.
- **C4, logging-down is checked only in `arm()`** (F5). `seek` arms the link directly, and so do Neutral after seek, `c1_push`, `c1_loaded_step` and `jog_back`. Put the `logging_failed` check in the one place the link is armed, or in one helper they all use.
- **C5, the S11 ranges** (F6) still accept:
  - `floor_hip_band` up to 620 (PLAN D6: 594);
  - `target_still_s` 300;
  - `d2_run_s` 6;
  - `b5_knee_abs_tol_deg` 90;
  - an empty `expected_commit`;
  - any `joint_vel` choice.
  Range-check them, require non-empty version and commit strings, and pin the observation choices to A2's.
- **C6, the armed check is outside the link lock** (F7). A console-close H on another thread can land between the check and the write, so T or `J<hip> 150` follows the H on the wire. Move the check inside `with self._lock` in `send_t`, `send_jog` and `send_seek`.
- **C7, exits** (F8).
  - `quit` saves before it sends H. Send H first.
  - A `\x03` read by `WindowsConsole.poll` raises with no H. Make it a hold plus the interrupt.
  - A log write that blocks (a network or synced folder, a hung stick) stops the loop inside the recorder lock. After M2 that drops rows instead, but still refuse an `out_dir` that is not a local fixed disk, or say why not.
- **C8, S3's rest:** show the pending console buffer in the prompt. Re-print the prompt plus `buf` after each `say()`.
- **C9, S4's A3 check posture:** start it from the 0.80 m posture the round-1 reviewer named. Today it runs from mid-ramp, with hips at 527/495. Run the floor to 0.80 m, H there, then check the refusals.
- **C10:** the re-home prompt and the `home()` docstring say "past ~560", but the gate is 540 (runner.py:787, 805-807). Make the text say 540.
- **C11, S9's per-joint age** (left open in round 2).
  - A joint whose segment stops parsing stays stale for 2 s with no abort.
  - 2686 of 20000 single-byte corruptions are accepted with a wrong PWM, and 146 with a wrong EN. One such frame in the second after an H now prints STILL DRIVEN - CUT POWER.
  - Add a per-joint age rule: abort when an armed hip or knee segment is older than the board limit (150 ms).
  - Make STILL DRIVEN need two consecutive frames that agree.
  - The jump filter can stay open.

## OPERATOR_SHEET.md and REPORT.md

- **`| REVIEW fw2 | Done. |` is stale.** The laptop's REVIEW fw2 finished 2026-11-28 with one confirmed critical, HOST-1. The record is `firmware/fixround-inputs/2026-11-28/review/laptop-fw2-review.json` on origin `feat/hall-calibration-end-detection` @ ab871677.
  - HOST-1: Neutral or T after Hold All, a jog abort, or a FAIL in a full `C` that leaves a hip at about 576-840 with its knee parked drives the knee to about 392, and the toe reaches the floor. The firmware has no knee/hip-out interlock outside calibration.
  - The runner's own paths exclude it: C SEEK must end in CAL ROBOT DONE, arm needs every joint at SENS E with a position, and the bridge clamps table hips to 560. But the sheet's Strokes row sends Nick through a full `C` in the GUI or menu, where HOST-1 is live.
  - Replace the row with: "REVIEW fw2 done 2026-11-28; HOST-1 is open until fw3. If a full `C` ends FAIL or ABORTED, or you press Hold All during it, send no Neutral and no T from the GUI or menu, and don't start the runner, until every left-out hip is jogged to its curl end. The knee/hip-out interlock exists only inside calibration."
- **REPORT.md:**
  - correct line 177 (M2) and line 168's "`arm` asks first" (M1);
  - in A3's coverage notes, list what A3 does not cover: the drain before close (the PTY keeps the bytes), the 150 ms post-H grace, and post-H prompts (A3 auto-answers y).

## Not this round: fw3 compatibility

fw3 is the next firmware round. Its job has not started; the host will send its wire changes when it reports. It adds:
- a host-silence watchdog that stops every motor when no command or keep-alive arrives for N ms (about 300-500 ms) while a joint is under J or T;
- a keep-alive command;
- a line by which a host detects the watchdog;
- a firmware refusal of knee T and Neutral in some hip-out state, whose scope fw3 decides.

Don't implement any of it now. Do keep this round's send paths funnelled through one or two helpers, so a periodic keep-alive can go in one place later.

Safety lens (e) lists what the compat round will have to change, from `$V/wf_r2_result.json`, safety → compat:
- **Silent while armed:** every armed menu prompt; the shadow modes (`observe`, `b4`, D2's 300 s shadow gate); the prompts inside steps with no ticker.
- **Silent under J:** the C1 push (one J, then 0.5 s of silence); the jog-back (up to 6 s).
- **The C1 loaded step:** up to 5 s silent after one hip T.
- **Low stream rates:** B3 at 5 Hz, and `b3_rates_hz` down to 1 Hz.
- **C SEEK:** silent for up to 900 s.
- **No way to learn of a firmware stop:** the runner has no line by which to learn that the firmware stopped the motors.
- **Floor net steps:** these can put a hip past 560 with knee T in the same line.
- **Refusal reporting:** an ERR line aborts in every state; anything else is ignored.

## Gates for the round

1. Your 6 runner unit files in both venvs, new tests included, with no test that can hang.
2. The full `tests/unit` in isaac_venv, with `PYTHONPATH=<wt>/parkour/parkour_tasks:<wt>/parkour:<wt>`, `--continue-on-collection-errors` and `-m "not jetson and not isaacsim and not socketcan"`. The failure set must equal base's (`$V/logs/unit_wt_base.xml`).
3. A2 in both venvs.
4. A3: every check passes, including the C9 posture change.
5. A fable·high review of this round's diff only. Fix or list what it finds.

Commit on `stand-net-robot-runner` as you go. Don't merge, push or touch other branches. Commit this file into the experiment folder as `runner/HOST_REVIEW_2.md`. Put the results and the new HEAD in a condensed wrap-up recap (it is capped at about 300 characters), and don't archive: the host re-verifies.

## Still Nick's (not for this round)

- The A4 push, after this round passes the host's re-check.
- D4's breakaway PWM floor.
- The laptop questions:
  - torch and pyserial on the laptop (a download only Nick can approve);
  - the recorder directory;
  - the yaw motors and cams;
  - whether COM6 still resets FRONT;
  - the IMU after the flash.
- The robot's mass. The laptop's stand notes now say somewhere in 88-159 kg, and PLAN D3/D4 use 159 kg. The laptop will weigh it on Nick's scale before any loaded stage.
