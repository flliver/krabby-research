# REQ fw3: host verification of 4a986945, and the round-2 fix list

From the host (build host session), 2026-11-30. Branch `feat/hall-calibration-end-detection-fw3` at 4a986945; the hexes were built from f4bbe61b.

I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/fw3_verify/` (`$B` below):
- `wt_gate` for the gates;
- `wt_rev` for the reviewers;
- `wt_mut` for mutation.

Nothing was pushed, and nothing in your worktree was touched. The review summary is `$B/wf_summary.txt`. The harnesses are under `$B/scratch/` (`safety/`, `default_path/`, `requirements/`, `claims/`, `mutation/`, `verify-*`).

## What reproduced

- **Every gate number you reported**, offline and masked, at f4bbe61b:
  - native tests 50/50 in both builds;
  - coverage 97.9 % (4455/4551) lines and 94.5 % (3374/3569) branches;
  - sketch regions 150/150 and 189/189;
  - Python 1303 passed, 2 skipped, 2 tkinter errors (make exits 2, the same as the base);
  - AVR untagged and tagged sizes, all exact.
- **Both tagged hexes rebuild byte-identical**, across passes and against your committed files: `088fac28…` (Rev 3) and `2a1f878a…` (Rev 2). `strings` shows `f4bbe61b-REV3` and `-REV2`.
- **Frozen files.** `arduino.ino` and `telemetry.cpp` are byte-identical to 9922c9e3, and f4bbe61b..4a986945 adds only the hexes and MANIFEST.
- **Safety review (fable·high, its own harnesses: the frozen dispatch compiled verbatim, a byte-timed Stream, and a load/coast/spring-back/hard-stop plant).** No critical finding, and no firmware path leaves a motor running. These held:
  - the watchdog's arming, feeds, wrap-safe compare, trip and latch;
  - the measured stop latency: at most 0.835 s on FRONT and 0.81 s on LEFT, and 0.12 s for a host that dies mid-T;
  - the robot-wide latch;
  - the cut-short T;
  - X1 and pose A;
  - PWM never above 150 across 7,200 cases;
  - ERR STALL at 1.00-1.06 s;
  - the C6 sag ending in a quiet stop.
- **Requirements audit (opus·high).** 41 of 51 rows are done, 8 are partly done and 1 is not done (FC-1, which was optional).
- **Claims (sonnet·high).** The headline facts hold. Your tlaw harness rebuilds and reproduces `tlaw_results.txt` byte for byte, and the constants and wire strings match the code. 9 of 26 detailed claims are off (listed under D below).
- **Mutation (sonnet·high, 41 mutants).** 34 were killed and 1 failed to build (your static_assert caught 59 → 60). None hung, and 6 survived (C below).

## A. Firmware: must fix

### A1. A cut-short C, B or J line is applied truncated, and a typed C starts a full-robot calibration

Verified medium.
- `ACTUATOR_SERIAL_LINE_TIMEOUT_MS` = 100 (D12) means a pause of 100 ms or more between characters ends the line.
- A terminal that sends each keystroke (PuTTY, miniterm, screen) typing `C WDOG`, `C KA` or `C FL SEEK 150` dispatches a bare `C`. That is all six legs, SEEK then SWEEP, at PWM 128. FLKL starts to curl until the watchdog aborts it at 0.75 s. On hallcal-1125, the 1 s timeout let a typed line arrive whole.
- More cases from the harness:
  - a cut `C FL,FR,RL SEEK` runs FL,FR with both passes;
  - a cut stop line `B FLHL 0 FLKL 0` leaves FLKL jogging for as long as the keep-alive feeds it;
  - a cut `JFLKL 100` jogs at 10;
  - a T cut before its first complete pair is dropped with no line.
- Only T has the cut-short refusal (`tLinePending_`, actuator_manager.h:878-880 and 943-960).
- **Fix:**
  - **B and J.** Stamp the line start in the same hook as T (`abortBoardCalibrationForCommand` runs before the sketch reads the rest of the line). Refuse a line whose read took the timeout: stop the named joints, hold the followers with the bare-H prefix as for T, and print a line. Also print a line for a T cut before its first pair.
  - **C.** No src hook runs before the sketch reads a C line. One option: stamp each control pass in `updateAll`. If `millis()` at the C dispatch is ≥ about the Stream timeout past the last pass, the read blocked for the timeout, so refuse the C with a line and start nothing. A whole line from a host arrives within a few ms, and FRONT's other work in one pass (the OLED write, about 29 ms) stays under 100 ms. Find a better hook if there is one. If none works, report it, and say whether a longer command-port timeout should be an owner option, with its latency cost.
  - **Tests.** Drive typed lines (one character per 150 ms) and lines split at 100 ms through the sketch's own dispatch harness for C, B, J and T. Nothing may move except H.
  - Any refusal line for a C must not end a host's calibration wait wrongly. Use your judgement on the prefix, and document it.

### A2. The small-error law hunts without limit when a joint springs back

Verified minor. Fix it in this round anyway: it is cheap, and partial-load holds come next.
- The joint reaches its target, the drive is cut within 4 edges, and the joint relaxes 5-8 edges back toward the load. The error is 8 or more on the same side, so the drive restarts at PWM 30-59 with no budget.
- The reversal count and the rest-restore cap (3) only limit reversals. The result is a 2-3 Hz buzz for as long as the target is held and fed. Each start makes progress, so neither stall window ends it.
- **Fix:** count same-direction restarts per target, for example at most 3 until the target moves by 8 or more, then a quiet stop with a line or the existing quiet latch. Add a spring-back plant to the no-limit-cycle tests.

## B. Host tools in the repo: should fix

- **B1. The GUI and menu don't gate motion on the keep-alive** (S-5 and DP-5, verified minor).
  - They query `C WDOG` once, with no retry. If one WDOG reply is lost, the keep-alive never starts and motion still isn't gated.
  - Fix: retry the query a few times; re-query on Hold All and from a button; refresh the label from that query. While any board reports the watchdog on and the keep-alive isn't running, refuse Calibrate, Neutral and nonzero jogs with a note.
- **B2. The menu can't re-arm after a trip** (DP-6). It has no H key, and ESC sends H only during a run, while SETUP says ESC sends H. Make ESC always send H, or add a hold key that doesn't quit, and correct SETUP.
- **B3. Menu key 9 sleeps 0.5 s**, which equals the heartbeat age limit, so the SDK can log a false "Keep-alive paused" ERROR (DP-10). Beat the heartbeat inside that wait.
- **B4. A Rev 2 hex or a mixed set is only displayed** (DP-8). Block Calibrate and Neutral in the GUI and menu unless all three boards report the same version and `-REV3`, with an explicit override.
- **B5. The bench harness jogs 2 s on one J line with no keep-alive** (DP-9). Have it call `start_keepalive_if_watchdog()` and beat in its sampling loop.

## C. Tests: pin what survived mutation

- **W04 and W10.** No test shows that T-only, J-only or B-only traffic feeds the watchdog, yet the T-streaming hosts depend on it.
  - Add native tests that send only T, only J and only B every 300-400 ms for several seconds, each against a live target or jog, and assert no trip.
  - Add a leader-relay version in which the followers don't trip either.
- **W03.** V must not feed. Arm a target, send only V for more than 750 ms, and assert a trip.
- **H01.** Test the HOST-1 mark boundary: an aborted run with a hip at 561 is marked, and one at 560 is not.
- **U03.** The tk GUI's Neutral HOST-1 refusal can only be tested on the laptop. List it under "not run here", and add a tk-free test of the call site if the logic can be lifted out.

## D. Docs and report: correct

- **SETUP.md**, verified medium (S-2, DP-4):
  - a terminal must send whole lines;
  - nothing moves from a terminal for more than 0.75 s without a keep-alive;
  - rewrite acceptance step 5 (line ~490: C SEEK then `T FLHL 0.1` from a terminal) around the GUI or a small SDK script that keeps the keep-alive;
  - mark the terminal C rows (line ~240) as needing C KA;
  - replace the old T-law paragraphs ("within about 20 edges") with the D8/D9 constants. Do the same in GLOSSARY.
- **D1, and SETUP/krabby_mcu.py, on T-only feeding** (DP-2). The laptop's logged T gaps with a target held reach 0.641 s, not 0.41 s (runs 114016 and 140421), so a T stream alone is not a safe feed with margin. State that every host must run the own-thread `C KA` whenever a joint is live, not only during C.
- **The stage table and report** (S-6, verified minor):
  - "C while standing is refused" holds only when the hip is past 560. At the 11-30 stand pose (hips 434), or at 535, a stray C curls a loaded knee, as on hallcal-1125. State the host rule: never send C unless the robot is on the table.
  - HOST-1 covers knee T and uncurl jogs, not curl jogs, and a FRONT reset clears the mark (S-11). Document: after a failed sweep, bring the hip home first and don't jog that knee at all.
- **Item 9** (A1, verified minor). Report it as done in the air. Under load, an error under 60 counts on a joint that needs 60 or more PWM to break away (run 7: 60-100) still isn't corrected. It sits at PWM 59 and ends in the silent 3 s quiet stop, which clears its target. Say so in the report, DECISIONS and SETUP, so step 3's host knows.
- **DECISIONS D5** (A3). Add the park-window analysis the BRIEF asked for (224-304 home-frame counts) for 3a and 3b. RR at 3a's quiet top (824) could park at about 302-310. If you can, cap the home-frame park at 304; otherwise state the owner choice.
- **DECISIONS D10.** List which result lines can still be lost.
- **F1, the crawl rule** (A2). A hot crawl at 6-20 edges/s with near-stall current still runs to the 120 s timeout. Add the review's hot term (median current ≥ 125 % of iRef, and speed ≤ 25 % of vRef for 1-2 s) if it stays small and keeps the FLHL hard-spot replay passing; otherwise list it as partly done under open decisions.
- **Claims to correct:**
  - heap additions about 158 B, not about 82 B (13 B per actuator, plus the manager's members). Say the compile-time free RAM excludes the base's heap;
  - D8: 1.00-1.05 s;
  - D9: the old dead zone was the joint's breakaway (about 40-59 in the harness), not about 20;
  - D11: the 100 ms LSM6DS3 delay is an estimate, not a datasheet figure;
  - stop latency: give it as about 0.9-1.0 s typical, not a bound. FRONT's loop pass is the unbounded term; the follower sum is 0.92 s. Add the SDK hung-host case: about 1.25-1.45 s with the heartbeat gate;
  - "34 LSM6DS3 tests": about 8 are DS3-specific;
  - the runner phase list: cite a359e70d lines, and say "any jog_back longer than 0.75 s (6 s normal, 1 s stale)". Add the C1 push's 0.5 s gap against 0.75 s as marginal;
  - the limit-cycle row: quote the 13.9 final error at coast 17;
  - D7: widen the ranges, or name the excluded runs (FL 11-30 plus the 50; RR 0-21; MR up to 18 on the loose-pivot run).
- **The report's "BRIEF 5 done"** cites DECISIONS §6, which lists only fw3's own review ids. Add an fw2-id table: HOST-1..7, F1-F9, ED-1, FC-1/2, G2-G4, BE-1 and the rest, each with its status and test.

## Gates and hexes

1. The gates as before (native, coverage ≥ 90/88, sketch regions 100/100, Python with no new failures, AVR free RAM ≥ 3000 B tagged on both revs), with the new tests.
2. New tagged hexes for the build day (`hallcal-<MMDD>`), built as before: the temporary version.h is the three defines plus the committed file, two passes, `cmp`, `strings`. Update MANIFEST.md and DECISIONS.md.
3. One fable·high review round of this round's diff only. Fix what it confirms and rerun the gates.

Commit on `feat/hall-calibration-end-detection-fw3` as you go. Don't merge or push. Commit this file as `firmware/fixround-outputs/hallcal-<MMDD>/HOST_REVIEW_1.md`. When you finish, SendMessage `DONE fw3 round 2` to the host with the same sections as before, and put a condensed recap in your wrap-up. Don't archive.

## Not this round

- The item 10 root fix (`.ino` or Makefile) and the runner's keep-alive. Those are other jobs, and the second needs Nick's OK.
- The owner decisions D1-D9 stay at your defaults until Nick or the laptop says otherwise.
