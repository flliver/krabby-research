# REQ run1: host verification of 16c8efb6 (round 5), and the round-6 fix list

From the host (build host session), 2026-12-02. Branch `stand-net-robot-runner` at 16c8efb6.

I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/` (`$V` below):
- `wt_r5` for the gates;
- `wt_r5_rev` for the reviewers;
- `wt_r5_mut` for mutation.

The review summary is `$V/wf_r5_summary.txt`. The harnesses are in `$V/scratch_r5/`: `fixcheck/`, `safety/`, `timing/`, `mutation/` and `verify-*/`. A separate fable·high pass checked this list against the code. Nothing was pushed.

## What reproduced

- **Your gates, offline and masked.** The host's result files are in `$V/rerun_results_r5/`.
  - Unit tests: 245 passed and 1 skipped (isaac_venv); 244 passed and 2 skipped (fwtest-venv). These are identical to yours, with no hangs.
  - A2: PASS in both venvs.
  - A3 immediate: 55/55, no accommodations.
  - A3 batched, three times: 55/55 each. Run 3 had one accommodation: `rule_floor_envelope_commanded`'s floor ramp hit the residual limit first (FLHL 0.258) and was redone.
  - A3 batched with `--load 16`: 55/55. One accommodation: on B2's blocked step target the firmware's ERR STALL beat the runner's pre-stall H (the runner fired after 0.74 s of PWM ≥ 60). It was accepted as T4-4 and re-homed.
  - A3 forced step stall (main): 37/37. It had the forced T4-4 (0.64 s) and one residual-first redo on `rule_floor_envelope_commanded` (FLHL 0.253).
  - A3 batched beside the full unit suite, as an independent load: 55/55, no accommodations.
  - Full `tests/unit`: 23 failed, 7571 passed, 209 skipped, 59 errors. The failure set equals base (82 = 82), with nothing new and nothing gone. Seven tests skipped here that passed for you; this shell is CPU-only and offline.
  - S4's plain 0.80 floor ramp peaked at a residual of 0.143 immediate and 0.185-0.212 batched, with no abort in the host's runs.
  - In every run, the armed service-pass gaps were p50 3.5 ms and p99 4.5 ms, and 0 armed gaps were over 100 ms apart from A3's own SIGSTOP.
- **Fix check (opus·high).** 26 of 30 items are done. B1, R4-2, M3 and the minors row are partly done; the gaps are A1, C1 and C3 below. 33 scratch mutants of the round's tests were all killed except the B3 span one (B3 below).
- **Safety (fable·high).** No critical or major finding.
  - The backlog rule only lengthens round 4's window, so it flags nothing round 4 wouldn't. Frames after a drain can still predate the H: at most about 1.9 frame sets on the laptop's logs, against `post_h_skip_frames` 2. That margin is thin, but it errs toward a false alarm, and it is unchanged from round 4.
  - Every caller treats an unverified watch as not clean: arm, `_arm_link`, seek, jog-back, the C1 pose and pushes, the loaded step, and B5's inclinometer check. No path arms after a dirty or unverified watch.
  - The reader never takes the recorder lock, and the raw queue is capped at 200000 rows. On quit, Ctrl-C, an exception or shutdown, the H is written before any recorder call.
  - R4-3 joins are in stream order, so they add no corruption beyond what the byte stream already has. Round 4 fed the cut head alone, which parsed wrong too.
  - R4-4 judges all three boards plus the link, sends no H, and leaves ERR FWD alone. On the laptop's 10 real C SEEKs, the worst silence per board is 0.125-0.36 s, against 0.6.
  - The torch pin still holds after StandNet loads: 1 thread.
- **Real-data timing (opus·high).** I replayed the laptop's four 11-30 logs through round 5's code:
  - 0 staleness trips in 64.6 armed minutes, line for line the same as round 4;
  - 0 false STILL DRIVEN on the 208 watchable stops, in every reader model from 0 to 40 µs/byte, with and without 15.6 ms clock ticks;
  - 0 never-drained watches (the only unverified ones are H's in a log's last 0.4 s);
  - C1 push validity: 0 of 2400 good pushes rejected;
  - B3 now passes at 16, 18, 30 and 60 minutes, where round 4 failed from 16. On the real logs back to back, past 20000 lines per follower, `since(mark)` matched an independent count in 48 of 48 windows.
- **Mutation (sonnet·high).** 50 mutants: 34 killed, no hangs, and the worktree was left clean. Of the 16 survivors, 13 are test gaps (D below), M28 is under A1, and M12 and M15 are equivalent or nearly so.

**Scope.** Only B1 and B2 change what the A4 soak prints. A1, A2 and B3 matter from the first armed step (A1 at D3), and C is the harness. All of it is this round, which is small.

## A. Must fix: safety gates

### A1. D3's force gate can reopen (medium; the fix check and the safety lens found it independently)

The safety verifier rated it medium and the fix-check verifier minor. The host takes medium, because it is a safety gate.

- `c1()` writes `old["rerun"] = res` right after the pose watch (`steps.py:670`), so each new re-run replaces the previous unfinished one.
- The scenario, reproduced through the real `c1()` with your R4-2 test's stub:
  1. FL's first run makes a valid PWM-128 push at 20 kg. `c1_force_at(128)` is 20, under 26, so the gate is open.
  2. An FL re-run tries 128 three times and never gets a valid push (the scale read 31 kg), then stops and asks. `c1_force_at` is None, which is right.
  3. Another FL re-run stops before its 128 push: the operator answers n at "Hand on the power cut, ready?", or it stops after only the 80 and 100 pushes. Re-run 2's pushes are gone, and `c1_force_at` is 20.0 again. D3's up-steps and the floor `run <h>` are allowed with no new measurement.
- So REPORT's M3 claim, "the gate can only close", doesn't hold. session.json also loses re-run 2's records; only the recorder's `c1_push` events keep the 31 kg.
- The same gap already exists on a leg's first run (not new this round). FR's first run tries 128 without a valid push (31 kg) and stops, and FL's 20 kg keeps the gate open.
- **Fix:**
  - Make "tried PWM p without a valid push" sticky per leg.
    - Set it as soon as an invalid push at p is recorded: before the save at `steps.py:686`, not only in the for/else at 691-693. A run that stops after one invalid try (the flex/lift stop at 688, or a restart) then keeps it.
    - Count a jog at p that was sent but never recorded as a try too: a dirty post-H watch at 730-731, or a Hold at the scale prompt at 736.
    - Clear it only on the next valid push at p, in the same run or a later one.
    - It must survive both adopt paths (`steps.py:682-685` and 697-701), including completion without a 128 push.
  - Alternative: keep every unfinished re-run in a list, and have `c1_force_at` apply the tried-without-valid rule to each leg's own pushes and to every listed re-run.
  - `c1_force_at` returns None while any leg holds that state for the PWM asked.
  - Keep every re-run's pushes in session.json.
  - Fix the stale comment at `steps.py:670`.
  - Settle mutant M28: `c1_force_at`'s join of an unfinished re-run's valid pushes can't be reached through `c1()`. Either test it directly or drop it.
- **Tests:**
  - the three-run sequence, still None after the stopped re-run;
  - the same, with the third run stopping after its 80 and 100 pushes;
  - a first run with only invalid 128 tries while another leg has 20 kg: None;
  - a 128 try that is invalid, then the run stops: None;
  - a 128 jog sent but never recorded (a dirty watch): None;
  - then a re-run on that leg with a valid 128 push at 22 kg: 22.

### A2. A post-H watch that never sees a drain sends no further H (verified minor, but a regression in a safety path)

- `_post_h_frames` (`runner.py:458-465`) returns nothing until `first_drain_after(t_w)` finds a drain, and nothing caps that wait. If the port isn't seen to drain within the watch, frames showing a joint still driven count as neither before nor after the H. There is no STILL DRIVEN, no H re-send and no `J<joint> 0`.
- Harness: `$V/scratch_r5/safety/test_r5_safety_harness.py::test_b3_never_drained_reader_a_driven_joint_gets_no_still_driven_and_no_h_resend`.
  - With the backlog rule: 0 H re-sends, 0 `J<joint> 0`, 0 STILL DRIVEN. The result is not clean, so it is still fail-safe for re-arming.
  - With round 4's rule on the same stream: 11 H re-sends.
- On the laptop this needs a reader slower than about 78 µs/byte (the stream runs at about 12.7 kB/s), or a stall inside the watch, so it's unlikely. But the H re-send is the automatic half of the STILL DRIVEN rule.
- **Fix:**
  - **The cap.** Cap the wait for the drain at t1 + max(3 × post_h_first_batch_s, 0.3 s).
    - Anchor it at t1 (the first line after the write), never at t_w. On the laptop, t1 can come up to a batch gap (0.41 s) after the write.
    - The cap must stay above the read-outs the backlog rule exists for: 0.17 s in your slow-reader test, 0.28 s at 40 µs/byte.
  - **Past the cap.** Judge STILL DRIVEN on the frames after the 60 ms window (skipping frames as now), so H and `J<joint> 0` are re-sent as in round 4; a false re-send is harmless.
    - If a drain is seen later in the watch, the drain rule still decides the verdict, and the watch is clean only if nothing was flagged.
    - If no drain is seen by the watch end, the result is unverified and never clean.
  - **If the watch ends before the cap**, apply the same time-window judgment in the end-of-watch path (the existing extend-once H re-send). For example, post_h_watch_s 0.5 with post_h_first_batch_s 0.15 puts t1 + 0.45 s past the watch end.
  - Put the joints judged driven in `driven`. Reword the message to say frames arrived but couldn't be placed after the H.
- **Tests:**
  - a reader that never drains, plus a driven stream: H and `J<joint> 0` are re-sent, and the result is not clean;
  - a drain seen after the cap, with undriven frames throughout: clean.

## B. Must fix: the soak's and B3's readings

### B1. The soak's "never drained" note fires falsely for a slower reader (verified minor; affects A4)

- `batches_without_drain` (`soak.py:86-105`) groups lines by the 5 ms receipt join. That starts to fail from about 18 µs/byte for FRONT's ~275 B lines (about 24 µs/byte at the 205 B average). Past that, each line becomes its own "batch", and only the last line of each read-out drains.
- On the real logs the share is 1.6-20 % at 18 µs/byte, 29-73 % at 20 and 62-90 % at 30, against the 1 % threshold, so the soak says stop and ask. On the same modelled data, the runner's watch never failed to drain.
- The laptop's readline cost is unmeasured, and 18-30 µs/byte is exactly the regime HOST_REVIEW_4 B3 asked the soak to diagnose.
- **Fix:**
  - Derive "never drained" from the drains themselves (the stretches between successive drains), never from the 5 ms join.
  - Note only a stretch longer than a post-H watch could tolerate. Use the same limit A2 uses for an unverified watch (post_h_watch_s less a few frames), as one constant shared by the soak and the runner.
  - Keep the "backlog never read 0" note.
- **Tests:**
  - lines 6 ms or more apart, every read-out ending at in_waiting 0: no never-drained note;
  - a real stretch that doesn't drain: the note.

### B2. The soak's mid-line drain test is one byte short for CRLF lines (verified minor; affects A4)

- The soak strips `\r\n` (`soak.py:236`) and tests `w_before < len(line) + 1` (`soak.py:66`). The firmware ends lines with println (CRLF). So when a driver fill ends between the `\r` and the `\n`, the soak misses the drain and chains two read-outs. The tee's `w0 < len(raw)` (`link.py:114`) is right, so the runner is unaffected.
- This hits about 1 in 200-250 fills that end mid-line. On the real logs it sends the read-out max to 0.32-0.34 s, and the implied post_h_first_batch_s to 0.49-0.53 s, against 0.0 and 0.015 without the splits. That is a bogus printout in roughly 10-25 % of 60 s soaks.
- **Fix:**
  - Carry the raw byte length in each soak row, or a ran-dry flag computed in the reader the way the tee does it.
  - Base the implied post_h_first_batch_s on p99 (or p99.9), not the max, and flag any value outside the settable 0.03-0.15.
- **Test:** a CRLF line with w_before = len(raw) − 1 makes the previous row a drain.

### B3. B3's and status's "batch span" reads 0 on the laptop (verified minor; found by two lenses)

- `RobotState._batch` joins lines at 5 ms on `time.monotonic()` stamps (`telemetry.py:233-243`). On the laptop those stamps tick every 15.6 ms (Python before 3.13), so every span is exactly 0. Even with a fine clock, a reader slower than 5 ms a line splits every line apart too.
- So B3 prints "batch span p99 / max 0.0 / 0.0 (post_h_first_batch_s 0.06)" even when the true read-out p99 is 0.09-0.15 s, as with a modelled 20-30 µs/byte reader. The laptop's real reader is unmeasured, though the logs imply 3.6 µs/byte or less. That is false reassurance on the very question the field was added for. The mutant that drops the span append survives.
- The soak has the same root cause. It computes and prints its own 5 ms-join "batch span" (`soak.py:116-124`, printed at 273), and it sets `implied["batched"]` from the 5 ms-join gap p50 (`soak.py:148`). Both collapse for a reader slower than 5 ms a line.
- **Fix:**
  - Report the drain-based read-out span in B3 and status: from the first line after a drain to the next drain, as `soak.readout_spans` does. Or summarise `post_h_result.first_readout_s`.
  - Stamp those spans with perf_counter, as the soak does, or print the clock resolution beside them. The Link stamps drains with `time.monotonic` (`link.py:82`, 210-217), which ticks at 15.6 ms on the laptop.
  - Print "no backlog reported" when in_waiting isn't available.
  - Retire or clearly label the 5 ms-join span in B3, status and the soak. Derive the soak's implied "batched" from the read-outs, not from the 5 ms-join gap p50.
  - Update OPERATOR_SHEET's B3 row and `soak.py:27-28`.
- **Tests:**
  - a 30 µs/byte reader through the tee makes B3's span come out above post_h_first_batch_s;
  - a read-out longer than 60 ms with 15.6 ms-floored stamps doesn't read 0.

## C. A3: gate hygiene and its numbers (verified minor)

### C1. The retries aren't limited to the modes that need them

- abort_case's residual retry (`rehearse.py:317`), S4's (733) and floor_ready's D2 loop_stall retry (229) also run in immediate, unloaded runs.
- So a runner regression there becomes 55/55 plus an accommodation, with exit 0: observation lag in immediate mode, or a genuine stall over 100 ms in D2. step_stall_verdict is already strict outside the batched and forced runs.
- **Fix:** allow the residual retries only when BATCHED, and the D2 loop_stall retry only with `--load` above 0 or BATCHED. Otherwise fail the check as before.

### C2. Unlisted retries and widened waits

- `rehome()` (471-485) now re-sends seek up to 3 times with no `accommodate()` and no count, and the new `s.rearm()` at 638 drops its count. Each retry could hide a false-dirty post-H watch. **Fix:** call `accommodate()` for every rehome or rearm retry, and put the refusal line and the try count in the results.
- The 2.0 s H-on-wire wait (305-311) applies to every abort case. It can't hide a failure today, because the runner writes the H before it prints ABORT. **Fix:** limit it to FORCE_STEP_STALL, or fail any case where h_on_wire minus latency exceeds 0.3 s outside the forced run.
- (nit) Before the residual redo, record the first abort's H-on-wire and T-after-H in the results.
- (nit, optional) A wire-time bound on the T4-4 acceptance would be stronger. If you add one, exempt FORCE_STEP_STALL, which delivers the H 0.9 s late on purpose, or stamp the H when the host reads it, before the delay queue.

### C3. A3's "max without the SIGSTOP" is really p99.9

- `_service_gap_summary` (`rehearse.py:1000-1002`) takes `top[k]` only when the runner's over-30 ms list has more than k entries, and p99.9 otherwise. So every session reports its p99.9 as its max.
- REPORT's max column (5.0-5.5 ms) therefore understates. The real armed maxima in your files reach 13.7 ms (load16 knee_breakaway75), 7.2 ms (load16 leg_spread) and 6.6 ms (run3 residual). In the host's runs the worst non-main session max is 8.1 ms (load16 knee_breakaway75).
- That is still 7× under 100 ms, and the "no armed gap over 100 ms" count is exact. But this is the data for Nick's 100 ms decision.
- **Fix:** use `arm['max']` when k = 0. When k > 0, exclude exactly the injected stall: keep the top N armed gaps with no 30 ms floor, or record the SIGSTOP's time. Regenerate REPORT's column.

## D. Tests for the mutation survivors

Each was verified; the severities are after verification.

- **M16 (minor):** the mid-line boundary w0 == len(raw) is untested. It isn't rare: it holds for the last line of every batch that ends on a newline. Add a scripted-tee case where each line's in_waiting before the read equals that line's length, and the previous line left exactly that many bytes waiting (non-zero after its read). Assert that only the last line is a drain.
- **M34 (minor):** R4-3's discard-to-newline reset. After the over-long fragment and its tail, feed one more whole line, and assert that it is returned and fed and that `_discard_to_nl` is False.
- **M33 (minor):** a partial's age counts from its first fragment. Feed three fragments 0.4 s apart, then the tail, and assert the line is dropped, never fed.
- **M36 (minor):** R4-4's closed-link warning. Run a seek with `link.sdk.running = False` (or the port closed). Assert "the link is closed" before link_silence_s, a `seek_link_silent` event with board `link`, and no H.
- **M37 and M38 (minor):** R4-4 warns once per silence, and again when the silence comes back. Assert exactly one FRONT warning for one silence. Then feed lines for about 0.2 s, go silent again, and assert a second warning, still with no H.
- **M04, M05, M07 and M08 (minor):** B3's marks.
  - In the monitor test, assert that `lines_per_batch.n` and the span n equal the window's counts (after B3's fix, the new drain-based spans' n).
  - Run the B3 rig test with two rates, and assert that the second rate's n values cover only that rate.
- **M19 (nit):** with drains [1, 2, 3], `first_drain_after(1.5)` is 2.0, `first_drain_after(3.0)` is None, and `first_drain_after(0.5)` is 1.0.
- **M22 (nit):** assert the never-drained note and its console wording, as A2 rewords them.
- **M14 (nit):** with RAW_QUEUE_MAX patched small and the writer stalled, the queue stays at the cap and `dropped` counts.

## E. Small

- **R4-3's aged partial (nit).** When a held partial ages out, its tail is still fed as a line of its own. Discard the tail up to the newline unless the read starts with a role tag, SENS/ERR/CAL/VER, or matches a boot pattern. (The age rule exists to keep the first boot line unglued after a mid-line reset, `link.py:52-53`.) Mirror both rules in the soak's reader, which has no age limit at all.
- **`Series.since()` past the cap (nit, unreachable today).** It silently returns the last 20000 values. Expose the truncation, or assert total − mark ≤ cap in B3, so a longer future B3 can't read a truncated window as whole.

## Gates for the round

1. Your 6 runner unit files in both venvs, with no hangs.
2. The full suite equal to base.
3. A2 in both venvs.
4. A3 immediate once, batched twice, and batched with `--load 16` once. Each must be 55/55 (or the new count), with:
   - accommodations only where C1 and the T4-4 rule allow them;
   - every retry listed (C2);
   - the true service-gap max (C3).
5. A fable·high review of this round's diff.

Commit on `stand-net-robot-runner` as you go, and commit this file as `runner/HOST_REVIEW_5.md`. Don't merge or push. Put a condensed recap in your wrap-up, and don't archive.

## Not this round

- **fw3 compatibility.** fw3 is final and pushed for the laptop's review: `origin/feat/hall-calibration-end-detection-fw3` at 8593ccd0, with hexes from 4746dd19. The compat round follows that review. It covers the keep-alive, C WDOG, ERR WDOG, the refused-line ERRs, the WARN lines, expected_version, A3 on the fw3 sim, and the pre-stall rule against fw3's T law (T4-4).
- **D4.**

## Still Nick's

- The A4 push, after this round passes the host's re-check.
- **Finding 7, before D3:** the floor residual limit, the ramp rate or the step size. The host's batched reruns hit the limit in 2 of 6 runs: 0.258 and 0.253, both on `rule_floor_envelope_commanded`'s ramp.
- **The 100 ms loop-stall limit.** With the torch pin, the worst true armed gap is 13.7 ms in your load16 run and 8.1 ms in the host's. C3 makes A3 report it properly.
- B4's ERR FWD policy (the host's default stands), and T4-6's tie to it.
- The laptop questions, as before.
