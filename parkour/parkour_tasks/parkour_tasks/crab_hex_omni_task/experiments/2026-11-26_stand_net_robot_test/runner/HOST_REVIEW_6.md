# REQ run1: host verification of fdc054e0 (round 6), and a small round 7

From the host (build host session), 2026-12-02. Branch `stand-net-robot-runner` at fdc054e0.

I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/` (`$V` below): `wt_r6` for the gates, `wt_r6_rev` for the reviewers and `wt_r6_mut` for mutation. The review summary is `$V/wf_r6_summary.txt`, and the harnesses are in `$V/scratch_r6/` (`fixcheck/`, `safety/`, `timing/`, `mutation/`, `verify-*/`). Nothing was pushed.

## Result: round 6 is accepted

No critical, major or medium finding survived verification.

- **Your gates reproduce** (results in `$V/rerun_results_r6/`).
  - Unit tests: 292 passed and 1 skipped (isaac_venv); 291 passed and 2 skipped (fwtest-venv).
  - A2: PASS in both venvs.
  - Full suite: 82 = 82, nothing new, nothing gone.
  - A3 with no accommodations, 55/55 each: immediate, batched three times, `--load 16`, and batched beside the full suite.
  - A3 forced: 37/37, with the forced T4-4 and one residual-first redo (0.274).
  - True armed max without the SIGSTOP: 7.7-11.6 ms.
  - S4's plain floor ramp: 0.139 immediate, 0.205-0.241 batched.
- **Fix check (opus·high):** all 15 rows are done, including every HOST_REVIEW_5 item, your review's 10 fixes and the follow-up's halves. REPORT's A3 table matches the committed results exactly.
- **Safety (fable·high).**
  - A1 holds. No path clears the mark wrongly; it survives both adopt paths and a reload; and D3 and the floor `run <h>` both call `c1_force_at`.
  - A2 is correct. A 40-trial property test through the real Runner and tee found no watch that ended clean without a drain, and a joint driven to the end always got a re-send.
  - LineJoiner is sound: 300 fuzz trials, bounded and in order.
- **Real-data timing (opus·high), on the laptop's 11-30 logs:**
  - 0 staleness trips in 64.6 armed minutes, line for line the same as round 5;
  - 0 false STILL DRIVEN and 0 H re-sends on the 208 watchable stops at every reader speed from 0 to 70 µs/byte, even with every joint driven before each H;
  - the soak's never-drained note and the runner's first genuinely unverified watch both start at 55 µs/byte, so they now agree;
  - B3's perf_counter read-out spans match the modelled truth in 126 of 126 windows;
  - C1 push validity is unchanged.
- **Mutation (sonnet·high):** 74 mutants, 51 killed, no hangs. The survivors are test gaps (B below) or equivalent.

## A. Fix (minor): A1's mark isn't on disk when the jog goes out

- `c1_push` sets the mark in memory and calls `session.save()`, which only queues the write for the writer thread, then sends the jog at once (`steps.py:741-745`). On this desktop's disk, the mark reached session.json 2.7 ms after the `JFLHL 128` write. Harness: `$V/scratch_r6/safety/test_r6_safety_harness.py::test_a1_the_mark_is_not_on_disk_when_the_jog_reaches_the_wire`.
- In-process exits are covered: the menu's finally saves, and SIGTERM and SIGBREAK become SystemExit. A hard kill is not: power loss, a BSOD or taskkill /F, between the jog and the next completed save. After a restart, `c1_force_at` can open D3 on another leg's reading.
- The window widens if the write fails. On Windows, os.replace can raise PermissionError while antivirus or an indexer holds the file. That only sets `write_error`, so the mark stays off disk through the operator's prompts.
- **Fix:**
  - In `c1_push`, set the mark and save before `r._arm_link`, while the runner is still disarmed.
  - Then call `session.flush(timeout ≈ 2 s)`, and refuse the push with nothing sent unless the write landed and `write_error` is None.
  - Only then arm and send the jog. A blocking flush after arming could trip the 100 ms loop-stall rule on a slow disk.
  - Narrow REPORT's "a crash" to "a crash after the mark is saved".
- **Test:** stall the writer by patching os.fsync to block, and assert that no `J<hip>` byte is written and the push is refused. Also assert that `c1_tried_unverified` holds the PWM in session.json at the moment `send_jog` runs; that kills mutant N09.

## B. Tests for the mutation survivors (each verified minor unless marked)

- **The drain cap's 0.3 s floor (N11, N13).**
  - Assert `post_h_drain_cap_s(Settings()) == 0.3`.
  - Driven pre-H frames read out over about 0.28 s, then a drain: the watch ends clean with no STILL DRIVEN. This kills N11; with a 0.2 s floor it false-dirties.
  - A never-draining port: STILL DRIVEN not before t1 + 0.3 s, and by about t1 + 0.35 s. This kills N13.
- **A3's D2 loop-stall retry gate (N61, N62).** Use a fake child for `floor_ready`, parametrised over (BATCHED, LOAD) = (False, 0), (False, 16) and (True, 0), returning D1 PASS, a loop_stall ABORT, D1 PASS, D2 PASS. Assert RuntimeError, or else exactly one `loop_stall_retries` entry plus one accommodation. The reviewer's demo is at `$V/scratch_r6/mutation/a3demo/demo.py`.
- **rearm and rehome retries as accommodations (N63, N64).** Use fake children: the first `arm` gives no armed event, and the first `seek` gives no homed event. Assert exactly one accommodation, one `*_retries` entry with the refusal line, and try == 1. The verifier's demos are in `$V/scratch_r6/verify-mutation/a3/` (`demo.py`, `demo_rehome.py`).
- **S4's BATCHED gate (N60).** Factor the retry decision, `(abort line, BATCHED) -> retry or stop`, into a helper shared with `abort_case`'s residual rule, and unit-test it both ways.
- **B3's clock and per-rate mark (N37, N39).**
  - In the floored-clock test, use a short read-out of about 20-25 ms and assert 0.015 < max < 0.035, so a 15.6 ms-floored monotonic stamp fails.
  - Give the two-rate B3 rig a scripted in_waiting port whose read-out count differs per rate. Assert that each rate's `readout_span_s['n']` equals its own count.
- **The soak's implied values (N33, N34, N35).**
  - Rows 6 ms apart with read-outs draining 0.2 s apart: `batched` True, `batched_from` 'drain intervals p50'.
  - p99 = 0.005: implied 0.03.
  - An implied value of about 0.2, with post_h_first_batch_s set to 0.15 so the p99 note is silent: the out-of-range NOTE fires.
- **A never-drained, undriven watch (nit; fix check F1).** Add the reviewer's probe, `$V/scratch_r6/fixcheck/test_fc_neverdrain_undriven.py`, as a unit test. A never-draining port with undriven frames for longer than the watch must give `wait_post_h()` False, clean False, all 12 joints unverified and the never-drained note. Optionally add the same check with post_h_watch_s 0.5 and post_h_first_batch_s 0.15, where the watch ends before the cap.
- **The soak reader's joiner age (N57, nit).** Drive `soak()` with a fake target that returns a fragment, nothing for more than 1 s, then a banner. Assert the banner row is clean and `partials_dropped == 1`.
- **Optional:** the N19 stub test (a link whose `first_drain_after` changes between calls); 16 entries in GapHist's top after 20 adds (kills N72); the 4096-byte boundary (kills N53).

## C. Nits, if each stays small (list any you skip in REPORT's open items, with the reason)

- **A residual redo's first abort and the 0.3 s H bound (S6-3).** `rehearse.py:329-337` judges the first abort only on "an own H exists" and "no T after it". Apply the same `h_late <= H_AFTER_ABORT_MAX_S` test before the redo, and record `h_after_abort_line_s` in `residual_redos`. Add a fake-host test with a first H 1.6 s late; the reviewer's harness is `$V/scratch_r6/safety/test_r6_a3_rules.py`.
- **session.json growth (S6-4).** `c1_runs` keeps every run whole, samples included, as well as `c1`, and each adopted re-run nests the old result under `replaced`. `Session.save()` runs `json.dumps(indent=1)` on the calling thread. D3 saves on every step with the net ticker armed. On this desktop that took 16 ms at about 1 MB, 70 ms at 4.3 MB and 321 ms at 19.7 MB, the last giving a loop_stall abort through the real `c1_push`. Keep the samples once (drop `samples` and `replaced` from the `c1_runs` copies), and say in REPORT how long a realistic session's save takes.
- **A legacy first run (S6-5).** A pre-round-6 session.json whose first run on a leg only tried 128 without a valid push still reads another leg's kg. Have `c1_force_at` also return None when any leg's adopted pushes, or any `c1_runs` entry, hold tries at that PWM with no valid one. The rule then doesn't depend on the mark alone.
- **B3's marks before the arm prompt (S6-6).** At b3_seconds 300, with a reader that doesn't batch, the truncation guard has about 10 % headroom, and the first rate's window includes the arm prompt. Take the marks and `ro_mark` after `r.arm`, just before t0.
- **The drain cap's docstring (R6T-1).** On real data the cap also fires with an instant reader, on about 5 % of watches. A mid-line drain is reported only when the next delivery's first line completes, 0.09-0.36 s later. That is harmless (no frame is past the window then, and there were 0 re-sends). Correct the `post_h_drain_cap_s` docstring and REPORT's A2 wording.
- **The ramped-target re-home (S6-2, by design).** PLAN expects the firmware to win on a ramp (D4), so the gate stays as it is. Tag each re-home with its case (`rehomes: [{'case': 'ramped_blocked_joint_aborts', ...}]`), and put "ramped-target home lost (PLAN-expected, D4)" in the A3 summary line. Then "no accommodation" can't be read as "no home lost".
- **The soak's undrained limit (fix check F2, nit).** 0.8 s assumes the frames after a drain arrive at frame rate. In fact they come with the next read-out, up to a batch gap later. Only a one-off stall over about 0.59 s, followed by a near-maximum gap, would leave a watch unverified with no NOTE; no modelled reader regime does it. Either note a stretch whose length plus the next drain interval exceeds post_h_watch_s, or say so in the docstring.

## Gates for the round

1. The six runner unit files in both venvs, with no hangs.
2. The full suite equal to base.
3. A2 in both venvs.
4. A3 immediate once and batched once, each 55/55 (or the new count).
5. A fable·high check of A's change, and a look over the new tests.

Commit on `stand-net-robot-runner` as you go, and commit this file as `runner/HOST_REVIEW_6.md`. Don't merge or push. Put a condensed recap in your wrap-up, and don't archive.

## Scope

- This round doesn't block A4, the receive-only soak; the A4 push question is with Nick. A matters before the first C1 push.
- Not this round: fw3 compatibility, which follows the laptop's fw3 review (expected tonight or tomorrow morning), and D4.
- Still Nick's: finding 7 before D3; the 100 ms loop-stall limit (true armed maxima 5.3-13.7 ms across your runs and the host's); B4's ERR FWD policy; the laptop questions.
