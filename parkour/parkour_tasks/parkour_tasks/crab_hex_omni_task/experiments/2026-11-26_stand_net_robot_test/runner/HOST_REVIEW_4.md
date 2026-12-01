# REQ run1: host verification of d5d25319 (round 4), and the round-5 fix list

From the host (build host session), 2026-11-30. Branch `stand-net-robot-runner` at d5d25319.

I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/` (`$V` below):
- `wt_r4` for the gates;
- `wt_r4_rev` for the reviewers;
- `wt_r4_mut` for mutation.

The review summary is `$V/wf_r4_summary.txt`. The harnesses are in `$V/scratch_r4/`: `fixcheck/replay.py`, `timing/replay_r4.py`, `verify-timing/t4_1_b3_cap.py`, `safety/`, `mutation/`. Nothing was pushed.

## What reproduced

- **Your gates, except one.**
  - Your worktree is clean.
  - Unit tests: 213 + 1 skip (isaac_venv) and 212 + 2 skips (fwtest-venv).
  - A2: PASS in both venvs.
  - A3 immediate: 55/55 in 412 s.
  - Full suite: equal to base (82 = 82).
  - **A3 batched did not reproduce** (see B1).
- **The batching fixes are real** (opus·high and fable·high timing and safety lenses).
  - I replayed the laptop's four 11-30 logs through your RobotState and Monitor. Over 64.6 armed minutes there were 0 staleness trips (round 3 had 175-192 a minute).
  - Injected faults are caught: a silent follower or a stopped segment within 0.44-0.49 s of board time at most, and a frozen FRONT within 0.6 s of host time.
  - Post-H: 0 false STILL DRIVEN on 369 real stop events, and 0-0.08 % in simulation (round 3 had 4-38 %).
  - C1 push validity: 0 of 2400 good pushes rejected (round 3 rejected 42-53 %).
  - The soak is truly receive-only: 0 bytes reach the board, and it opens the port with DTR off.
  - Round 3's M1, M2 and arm-override harnesses still hold.
  - 34 of 35 fix items are done.
- **Mutation** (sonnet·high, 45 mutants): every round-3 survivor is now killed, including the two former hangs. 8 new survivors are listed under C.

## Must fix before A4

### B1. A3 batched is not reproducible: `s4_floor_raw_step_refused_after_floor_h` failed 3 of 3 independent reruns, and the leg_spread session is flaky

- My gate run gave 52/54 (479 s). It failed on:
  - `s4_...`: refusals 5, T 0, but `hips_at_h` was 502 against the wanted ≈ 397;
  - `leg_spread_session_completed`: D2 aborted on `loop_stall: 102 ms`.
- The mutation reviewer's unmutated rerun gave 53/55, failing on `s4_...` and `leg_spread/rule_leg_spread_floor`. Its N31 run gave 54/55, failing on `s4_...`.
- Your committed 55/55 batched result is a single pass, and the B5 gate ("every check passes in both modes") isn't backed by it.
- **Fix:**
  - Find why, under batching, `run 30 0.80` leaves the hips at the start posture when the S4 check sends its H. It could be a stale mode, an abort that isn't drained, or a fixed `sleep(5.0)` that batching outruns. Make the check wait on the plant's hips reaching 0.80 m, or on the runner's mode event, not on a fixed sleep.
  - Make the leg_spread session robust too.
  - Then run A3 batched **3 times**, plus once under background load (for example a parallel `stress`-like CPU loop, or the unit suite running beside it). Report every run. A gate pass means 55/55 in every run.
- **The 102 ms loop-stall abort is a decision for Nick.** PLAN's absolute 100 ms limit has no margin, and a 102 ms service gap under modest host load aborted a 15-minute D2.
  - Don't change the limit.
  - Measure and report the runner's service-gap distribution (p50, p99, max) in every A3 run.
  - Add it to the soak and to B3's report, so the laptop can show how close Windows runs to 100 ms.

### B2. B3's gate falsely FAILs once the connection is about 17 minutes old (verified major)

- `telemetry.py` caps `follower_front_gaps`, `board_gaps`, `batch_gaps` and `batch_sizes` at 20000 entries (lines 204, 216, 225).
- `b3` records `len(list)` at the start of each rate (`steps.py:342-344`) and later slices `list[since:]`. Once a list is at its cap, that slice is empty. Then n = 0, and `steps.py:386` FAILs every rate with "a follower ... sent none", pointing at D4.
- Each follower adds about 19.5 entries a second, and B3 runs after C SEEK, B1 and B2 in the same process.
- The verifier's harness is `$V/scratch_r4/verify-timing/t4_1_b3_cap.py`.
- **Fix:** give each list a total-appended counter and take `since` against it, or have B3 collect its own per-rate data with a tap-like collector. Add a test that runs a B3 rate after more than 20000 follower lines.

### B3. The post-H 60 ms first-batch window assumes the reader drains a batch in under 60 ms (verified medium)

- `_post_h_frames` (`runner.py:387-402`) counts any line stamped more than 60 ms after t1 as produced after the H. Two things can stretch a batch's stamps past that:
  - **(a) A slow reader.** pyserial's readline reads one byte at a time. Here that costs 1.6 µs a byte; on the laptop the cost is unmeasured. Simulation holds up to about 20 µs a byte and false-trips at 30.
  - **(b) The recorder lock.** `Link._on_rx` calls `recorder.raw` on the reader thread, and that call can wait up to 50 ms for the lock while `_hold` flushes after H #3. With a slow disk, every line of the first post-H batch is stamped about 50 ms later.
- The result is a false "STILL DRIVEN - CUT POWER" after an H sent while a joint drives: the end of each C1 push, a jog-back, an abort.
- **Fix:**
  - Never let the reader thread block on the recorder. Use `acquire(blocking=False)` and count the drop, or hand the rows to a writer thread.
  - Have the soak log `in_waiting` after each readline. Report each burst's read-out span, and print a NOTE when its p99 is above `post_h_first_batch_s`.
  - Put the batch spans in B3's report too.
  - Better, if it stays small: define "the first batch after the H" by the backlog (lines read until `in_waiting` first reaches 0 after the write), not by host time.
  - Add a test that drives the real reader path (TeeSerial.readline stamps) with a slow per-byte read and a held recorder lock.

## Same round: tests (mutation survivors; each was medium unless noted)

- **N19.** The "session saves never block" test (S3-3) is vacuous. It patches `Path.write_text`, which the writer thread never calls. Patch the real write path instead (`builtins.open` for the .tmp file, or `os.fsync`/`os.replace`) to sleep 0.5 s. Assert that `save()` returns in under 0.1 s and that `flush()` later finds the data on disk.
- **N30 and N31.** C1 push validity is only tested on the passing case. Add three tests:
  - frames with |PWM| < 0.9 × cmd give applied False;
  - raw moving by ≥ `c1_still_edges` over the last `c1_still_frames` frames gives valid False, with the "NOT still" message;
  - fewer driven frames than `c1_still_frames` gives valid False.
- **F2 (minor).** B2's `watch()` and `b3_latency` now read every frame, but nothing tests them. Add a rig test for each with batched frames.
- **N34 (minor).** Rate-limit the STILL DRIVEN H re-send, with a test: over 1 s of driven stream, about 10 H's, not one per pass.
- **N33 (minor).** Pin the `link_silence_s` range: 0.44 and 0.71 are refused; 0.45 and 0.7 are accepted.
- **N26, N27 and N28 (minor).** Never-seen counts as infinitely stale for followers, joints and the IMU. Add one test each.

## Same round: smaller fixes

Do each one if it stays small; list any you skip in REPORT's open items, with the reason.

- **R4-2.** A c1 re-run that stops after the pose still drops that leg's earlier pushes, and that can open D3's force gate (FL 27 kg replaced by an empty list). Replace a leg's result only when the new run has its own valid PWM-128 push. Until then keep the old pushes, or mark the leg incomplete so `c1_force_at` refuses.
- **R4-3.** `link_silence_s` 0.6 s sits above the port's 0.5 s read timeout, so a stall of 0.5-0.6 s inside a line is parsed as two lines. Hold a read that doesn't end in a newline and prepend it to the next one, or drop it; never feed it as a line.
- **R4-4.** C SEEK runs with every staleness and link rule off. While `seek()` waits, check the link and each board's host-time silence, and print a warning at once ("link silent during C SEEK: H cannot reach the robot"). Send no H, so the ERR FWD policy is unchanged.
- **T4-2 and T4-9.** Docs only:
  - in OPERATOR_SHEET and REPORT, state that a clean post-H watch shows the joints undriven, not that the H arrived, and that on the laptop the blind window is about 0.5 s;
  - rewrite REPORT.md:179, which still describes the superseded 20 ms-join rule, to describe the fixed 60 ms window and the 2-frame skip.
- **T4-6.** `follower_stale_frames` = 3 has zero margin over a real relay loss, which is a gap of exactly 3 frames. Have the soak note when the observed max equals the limit. In REPORT, tie this to B4: if Nick changes the armed ERR FWD policy, raise the limit to 4.
- **T4-7.** Report the observation's age (p50, p95 and max per stage) in B5's and D2's gates. On the laptop it is up to about 0.37 s, against the action_delay 0 that A2 checked.
- **T4-8.** Report B3's latency as a range. The upper bound is counted from the send. The lower bound is counted from the first line after the post-H-style window. Gate nothing on the upper bound.
- **F3.** In A3 batched, start each session at a random offset into run 4's gaps, or draw them i.i.d., and splice the 0.41 s max early (by about the 50th batch), so the short sessions see it too.

## Not this round

- **fw3 compatibility** (the keep-alive, the watchdog lines, `expected_version`).
  - fw3 round 2 is now under the host's review. Its wire protocol is stable: C WDOG, then `C KA` every 100 ms from its own thread whenever a joint is live; `ERR WDOG`, then H to re-arm.
  - fw3 round 2 also adds `ERR B|J|C refused (line cut short)` lines.
  - The compat round follows once fw3 is accepted.
- **The pre-stall rule against the loaded ramp** (T4-4; still loses to the firmware's 1 s ERR STALL under batching). It waits for fw3 and D4, which are Nick's.

## Gates for the round

1. Your 6 runner unit files in both venvs, with no hangs.
2. The full suite equal to base.
3. A2 in both venvs.
4. **A3 immediate once, and batched 3 times plus once under load.** Each must be 55/55 (or the new count), with the service-gap distribution reported.
5. A fable·high review of this round's diff.

Commit on `stand-net-robot-runner` as you go, and commit this file as `runner/HOST_REVIEW_4.md`. Don't merge or push. Put a condensed recap in your wrap-up, and don't archive.

## Still Nick's

- The A4 push, after this round passes the host's re-check.
- The loop-stall limit (B1), once there's data.
- The pre-stall rule and D4, after fw3.
- B4's ERR FWD policy (the host's default stands).
- The laptop questions: torch and pyserial on the laptop (a download), the recorder directory, the yaw motors and cams, COM6 resetting FRONT, and the IMU (an LSM6DS3 arrives Dec 2).
- The robot's mass.
