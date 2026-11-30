# REQ run1: host verification of a359e70d (round 3), and the round-4 fix list

From the host (build host session), 2026-11-30. Branch `stand-net-robot-runner` at a359e70d.

I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/verify_run1/`, called `$V` below:
- `wt_r3` for the gates;
- `wt_r3_rev` for the reviewers;
- `wt_r3_mut` for mutation.

Nothing was pushed, and nothing in your worktree was touched.

## What reproduced

- **All your gates.** Your worktree is clean at a359e70d, and firmware/ is unchanged.
  - Unit tests: 161 + 1 skip (isaac_venv) and 160 + 2 skips (fwtest-venv).
  - A2: PASS in both venvs.
  - A3: 44/44 in 404.1 s.
  - Full `tests/unit`: 23 failed, 7485 passed, 211 skipped, 59 errors. The failure set equals base (82 = 82), nothing new and nothing gone.
- **Round-3 fixes** (opus·high, item by item): 28 of 29 items are done. C3 is partly done: the c1_loaded_step half has no test.
- **Both round-2 hazards are gone.** The reruns were fable·high.
  - The M2 deadlock: 400/400 real SIGINTs each way left whole lines with H last and no hang. All 20 of the 20 forced cases that deadlocked in round 2 now exit cleanly.
  - The M1 arm override: cases B2 and C refuse, with nothing sent.
  - Your fable review's Major 1 and Major 2 hold, with no endless loop and no blocked operator H.
- **Mutation** (sonnet·high, 38 mutants): M35 and every round-2 survivor are killed fast, and none hangs. Of the 29 new round-3 mutants, 7 survive and 2 hang (see M4 below).

Full findings, verifier verdicts and harnesses: `$V/wf_r3_summary.txt`, the workflow journal, and `$V/scratch_r3/` (`safety/`, `timing/`, `mutation/`, `verify-*`).

## The new problem: the laptop's serial batching

The laptop measured this on 11-30, with its own tool `stand_drive.py` reading the robot.
- Its serial reads arrive in batches. The gap between batches has a median of 0.156 s and a p95 of 0.33 s in run 4; runs 2, 7 and 8 have medians of 0.047-0.063 s.
- The max is 0.344-0.36 s in every run, and once 0.41 s.
- The data is in `firmware/fixround-inputs/2026-11-30/` on origin `feat/hall-calibration-end-detection` @ 9922c9e3: `runs/*.log.gz`, every RX line with its host time.

A3's PTY delivers each line as soon as it is written, so A3 cannot see this.

Every timing rule below stamps frames with host receipt time (`TeeSerial.readline`). Replaying the laptop's real logs through your Monitor reproduces the aborts.

One thing is unproven: whether your SDK reader batches the same way `stand_drive.py`'s does. The soak in B1 settles that at A4.

## Must fix before A4

All of B1-B5 were confirmed by an independent verifier with its own harness. None is a motion hazard: each fails safe, with an H. But between them they block every armed step on the laptop.

### B1. Follower telemetry age false-aborts at every arm (major)

- `follower_age_s` = 0.150 on host receipt time (`monitor.py:124-127`, `config.py:38`). Under the laptop's batching, LEFT/RIGHT go over 150 ms at most batch gaps.
  - In the harness that is 175-192 aborts per armed minute, in a hold, a 10 Hz T stream or a loaded floor stream.
  - The first casualty is the start sequence's Neutral after C SEEK (`runner.py:813`). Nothing from B2 to D3 can run.
- The settings range caps it at 0.3 s (`config.py:132`), which still aborts 33-41 times a minute.
- **Fix:** make staleness batch-immune, keeping PLAN's intent of 150 ms of board time.
  - FRONT relays the follower lines in order, so judge a follower stale when the stream holds about 150-200 ms of board frames (a count of FRONT frames) with no line from that follower.
  - Keep a separate absolute host-silence limit for "the link is dead". Range-check it, and set it from the measured batch max (about 0.5-0.6 s), below fw3's planned watchdog of about 750-1000 ms.
  - Keep `front_age_s` above the batch max with margin. Today it is 0.5 s against a simulated max of 0.41-0.46 s.
- **B3's gate** (`steps.py:361`, follower host-gap max < `follower_age_s`) can never pass under batching, and its latency numbers come out inflated by the batching.
  - Gate on board-side frame counts instead.
  - Report the host batch-gap distribution separately, as the measured input for the absolute limit.
  - Read latencies from the first frame that shows the motion.
- **Add a receive-only port soak**, for example `stand_runner.py soak --seconds 60`.
  - It opens the port and sends nothing.
  - It logs each line's receipt time, the lines per read batch, and the frames per board per second.
  - It prints the gap distribution and the limits it implies.
  - The laptop runs it first at A4 (opening the port resets FRONT; nothing moves). If your reader does not batch, the limits simply stay tight.

### B2. The post-H 150 ms grace gives false "STILL DRIVEN - CUT POWER" under batching (medium)

- `_post_h_service` uses a fixed `t_ref = t0 + 0.15` on host receipt times (`runner.py:351`). A frame the board produced before the H took effect can arrive after H + 150 ms.
- The verifier's harness shows false STILL DRIVEN on 4-38% of H's sent while joints drive. Each one makes the watch dirty, so arm, the C1 push, jog-back, seek and B5 then stop-and-ask. On a loaded stand it also tells the operator to cut power for nothing.
- **Fix:** judge "after H" in the stream, not on the host clock.
  - Count per-board frames received after the H's write returns, and skip the first K of them, sized for one board frame plus relay.
  - Or, if the firmware prints a line on H, use only the frames after that line per board.
  - Make the grace a range-checked setting, informed by the soak.
  - Keep the two-agreeing-frames rule, and add S3-5's re-send (below).

### B3. C1 push validity rejects about 45% of good pushes under batching (medium)

- `collect()` (`steps.py:614-627`) takes only the latest record per service pass. A batch of 3-8 frames therefore becomes one sample, and the 0.3 s still-window often holds a single batch.
- Good pushes come out "NOT still". Each repeat is another loaded push on the FL mount.
- **Fix:** read every frame from `state.samples[hip]`. Judge "still" on the last N frames (about 5), not on a host-time window. Judge "applied" as any frame with EN 1 and |PWM| ≥ 0.9 × cmd.
- Do the same in B2's `watch()` and `b3_latency`.

### B4. `ERR FWD <ROLE>: line overflow` sends H in every state (medium)

- The firmware prints "ERR FWD RIGHT/LEFT: line overflow (>337 B), discarded", at most once a second per follower. The robot did so after loaded stands on 11-30, and on the laptop it aborted C SEEK three times.
- `telemetry.py:111-112` makes any "ERR " line an err event, and `monitor.py:82-83` makes it a trigger with no armed check. So the runner:
  - aborts C SEEK part-way, which can leave a hip out with its knee parked (the HOST-1 state), and can stop the only recovery from working;
  - clears floor proc_pass while idle;
  - H's the standing robot in D2/D3.
- fw3's review found the cause: two follower lines fused after FRONT's 256-B RX ring dropped bytes. fw3 will document the line as a relay loss and recommend a host policy.
- **Host decision** (Nick may overrule; this changes PLAN's "any ERR line aborts"): classify `^ERR FWD (LEFT|RIGHT): line overflow` as one lost follower line.
  - Always log and count it, and show the count in `status` and the end event.
  - While disarmed or during C SEEK: no H, and no proc_pass clear.
  - While armed: abort as today. The lost line might have been an ERR STALL.
  - Every other ERR line (ERR STALL, ERR HOME, refusals) stays an abort in every state.
  - Add a test with the exact line in each state.

### B5. A3 must see the batching

- Add a batched-delivery mode to A3's PTY bridge. It holds the runner-bound lines and releases them in batches drawn from the laptop's measured gaps; use run 4's distribution and the 0.41 s max, or replay the `runs/*.log.gz` gaps.
- Run every A3 check both immediate and batched. Both must pass.
- This is the gate that would have caught B1-B3.

## Same round: the test gaps from mutation (each medium)

### M4. Make every test fail fast, and pin what is untested

- **Two mutants hang the gate.**
  - Removing B5's post-H wait hangs `test_c3_b5_hands_on_prompt_needs_a_clean_watch`: the fallback answers "n" at a float prompt.
  - Removing `_arm_link`'s logging check hangs `test_c4_no_path_arms_the_link_while_logging_is_down` for 900 s in `seek()`.
  - Fix: make the scripted console's fallback depend on the prompt type, and bound every prompt loop.
  - Add a per-test wall-clock guard (a thread plus `faulthandler`, about 60 s, no pytest-timeout), and in the rig, make `service()` raise after a test-time limit.
- **Untested properties, each with a surviving mutant.** Add a test for each:
  - J2: a failed H write must leave the post-H result dirty, starting from None and from clean. Then arm must refuse with no T.
  - C3b: c1_loaded_step's end-of-step dirty-watch stop.
  - R02: `_arm_link`'s own `post_h_clean()` gate, covering running, dirty and unverified, plus `neutral(after_seek=True)`.
  - E05: `emergency_h`'s 0.2 s link-lock timeout. Hold the lock in one thread and call `emergency_h` from another; H must be on the port within 0.5 s.
  - E03: `Recorder.close`'s timed acquire. With the lock held, close must return within 2 s.
  - C7c: a console Ctrl-C key inside `drain_input` must put H on the port before the KeyboardInterrupt.
  - E01 / M2a: `emergency_h` must never call the recorder. Assert it directly, not through the 50 ms timeout.
  - C2: test the timing, not the kwargs. With `os.fsync` and the raw write patched to sleep 250 ms, H #2 and #3 must reach the port within 0.2 s of H #1, through `_hold` and through `abort()`.

## Same round: smaller fixes

Do each one if it stays small. Any you skip goes in REPORT.md's open list, with the reason.

- **S3-2:** C1 fails open on a hip whose position is missing or NaN. In `knees_with_hip_out`, treat a missing, NaN or stale hip as out. Add those cases to test_c1.
- **S3-3:** the session file.
  - Run `out_dir_problem` on the session file's folder at start.
  - Never save while armed: queue the save until disarmed, or write a temp file and `os.replace` from a writer thread.
  - Send H #2 and #3 inline in `_hold`, before any unwinding.
  - Correct REPORT's C2 row.
- **S3-5:** a joint with a single driven frame after the grace gets no re-send.
  - At the watch's end, if `last_driven` is non-empty, re-send H and `J<joint> 0` for the jogged joints and extend the watch once.
  - Carry the jogged set into the stop-and-ask's fresh watch.
- **S3-6:** C3 at C1's first hands-on prompt. After the posture `tool_h`, call `wait_post_h()` and stop if it isn't clean, as B5 does.
- **S3-7:** in `Link.close`, catch each `send_h` separately, so one failed H never skips the rest. Note in REPORT that M2's tests are POSIX-only, and that `serialwin32` shares one OVERLAPPED between writes.
- **S3-8:** print one console line when the dropped-row count first rises, and print the total at exit on the console.
- **S3-9:** a refused or early-stopped `c1 <leg>` must keep that leg's earlier pushes. Assign the new result only after the pose is set.
- **S3-10, and the fix check's F4:** the sheet says "seek" when telemetry never returns, but only a restart works, so say "restart". Window-close H is best-effort and untested on Windows, so tell Nick not to rely on it. Name the two writes that bypass the send funnel: `emergency_h` and the SDK's H inside `connect()`.
- **Timing F7:** B5's 3° left/right tolerance sits inside the firmware's ±19-edge drive-off band, which is about ±2.4° per knee. Compare each reading with the expected angle at that knee's measured position from telemetry at the H, at about ±2° for the phone. Keep the 5° absolute check as the sign catch.

## Not this round

- **fw3 compatibility.** fw3 started on 11-30 and is not done. It will add:
  - a host-silence watchdog of about 750-1000 ms;
  - a keep-alive;
  - a watchdog-detection line;
  - HOST-1 refusal lines.

  The safety lens's compat list in `$V/wf_r3_summary.txt` gives the details: armed-and-silent phases, the jog-back's single J, C SEEK's 900 s, a keep-alive thread's lock and liveness gate, and which lines the keep-alive may be. Keep the send funnel, so the keep-alive goes in one place.
- **The pre-stall rule against the loaded ramp.** The rule is PLAN's (≥ 60 PWM, < 3 edges, 0.5 s), pinned in `config.py:135-136`.
  - Under the robot's weight FRONT ramps 5-10 PWM per frame, so a loaded FRONT joint can be stopped before it breaks away, and under batching the firmware's 1.0 s ERR STALL can win, which clears the home.
  - fw3 item 8 changes the ramp itself. Re-derive this rule after fw3, together with D4, which is Nick's.

## Gates for the round

1. Your 6 runner unit files in both venvs, with the new tests. No test may hang; prove it with the per-test guard.
2. The full `tests/unit` in isaac_venv, as before. The failure set must equal base (`$V/logs/unit_wt_base.xml`).
3. A2 in both venvs.
4. A3, every check passing both immediate and batched (B5).
5. A fable·high review of this round's diff only. Fix or list what it finds.

Commit on `stand-net-robot-runner` as you go. Don't merge, push or touch other branches. Commit this file into the experiment folder as `runner/HOST_REVIEW_3.md`. Put the results and the new HEAD in a condensed wrap-up recap, and don't archive: the host re-verifies.

## Still Nick's

- The A4 push, after round 4 passes the host's re-check. The laptop then runs the soak first.
- B4's ERR FWD policy (the host's default is above), the pre-stall rule, and D4's breakaway PWM floor, all after fw3.
- The laptop questions:
  - torch and pyserial on the laptop, which is a download only Nick can approve;
  - the recorder directory;
  - the yaw motors and cams;
  - whether COM6 still resets FRONT;
  - the IMU after the flash. A LSM6DS3 breakout arrives Dec 2, and fw3 item 12 adds support for it.
- The robot's mass: somewhere between 88 and 159 kg until the laptop weighs it.
