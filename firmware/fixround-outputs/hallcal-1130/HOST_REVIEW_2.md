# REQ fw3: host verification of f5655817 (round 2), and the round-3 fix list

From the host, 2026-11-30. Branch `feat/hall-calibration-end-detection-fw3` at f5655817, with the hexes built from 53f2788a. I verified it in detached copies under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/fw3_verify/` (`$B` below): `wt2_gate`, `wt2_rev` and `wt2_mut`. The summary is `$B/wf2_summary.txt`, and the harnesses are under `$B/scratch2/`. Nothing was pushed.

## What reproduced

- **Every gate number, offline and masked, at 53f2788a:**
  - native 50/50 in both builds;
  - coverage 97.9 % (4543/4642) lines, 94.4 % (3520/3729) branches;
  - sketch regions 150/150 and 189/189;
  - Python 1540 passed, 2 skipped, 2 tkinter errors;
  - the AVR sizes, untagged and tagged.
- **Both tagged hexes** rebuild byte-identical across passes and to your committed `76a94cde…` (Rev 3) and `a690ff4e…` (Rev 2). `strings` shows `53f2788a-REV3` and `-REV2`.
- **The firmware safety review (fable·high, 15 harnesses) found no firmware path in round 2 that moves a joint differently from the whole line, and no whole host line that is refused:**
  - 7,434 split and typed T/B/J/C runs went through the frozen dispatch with a byte-timed Stream;
  - no line split by 99 ms or less was refused;
  - 28 whole-line batches of up to 690 B passed on all three boards;
  - every cut T, B or J stopped all 18 joints, with no partial stop across legs.
- **Fix check (opus·high):** 45 of 48 items are done. Round 1's mutation survivors W03, W04, W10 and H01 are now killed.
- **The laptop's question.** `J<joint> 0` clears that joint's T target on f5655817, end to end through the sketch, on a leader and a follower, and while latched. It is pinned only at the actuator level (see A3).

## A. Must fix

### A1. Menu key 0 (Neutral) defeats ERR STALL (verified major)

- Round 2's F3 fix makes every menu pass send a jog frame. In the key-0 branch, `send_jog_frame()` now writes an all-zero 18-joint B frame before each Neutral T, every ~0.3 s while the key is held (`firmware/__main__.py` ~557).
- Each zero pair runs `manualDrive(0)`: the target, the stall-guard window and the stall latch are all cleared. The next T then starts a fresh ramp, so the 1 s stall window never completes.
- Measured, with FLHL blocked and key 0 held for 20 s:
  - round 2: no ERR STALL, 59 drive starts, energised 17.6 s (12.9 s at PWM ≥ 60), peak 150;
  - round 1: ERR STALL at about 1 s.
- Free joints also arrive in pulses, in 6.0 s instead of 4.1 s.
- The B+T pair is 263 B back to back, more than the 255 B a 256-B ring holds.
- **Fix:** in the key-0, V and K branches, send the jog frame only when it changes something: a jog key is held, or `prev_jog` has a nonzero entry. Zero only those joints; otherwise send the T alone, as round 1 did. Add a menu test: holding 0 with no jog key writes no B frame. Add a menu-plus-firmware test: a stuck joint under a held key 0 reaches ERR STALL within about 1.1 s.

### A2. A refused `C KA` feeds FRONT but is not relayed (medium)

- A `C KA` dispatched 100 ms or more after FRONT's last stamp is refused with `ERR C refused (line cut short)`. That happens behind a V that blocks 100 ms or more, behind a cut line's read, or on the first pass after boot.
- `noteHostCommand` has already fed FRONT's watchdog, but the KA is not forwarded. A follower with a live jog or T and no other forwarded traffic then trips about 0.75 s later while FRONT looks healthy.
- The ERR line is unthrottled, up to 10 a second at the KA rate. A host that aborts on any ERR turns one stale-stamp event into a stop.
- **Fix:**
  - relay `C KA` to the followers before the cut-short check; relaying is harmless, and a KA has no payload to truncate;
  - limit the refusal line's rate (at most one per second, as the overflow line is);
  - add a test that a refused KA still feeds both followers.

### A3. Pin `J<joint> 0` above the actuator level (medium; the laptop's stand tool relies on it)

- Mutant J0f survives every test: `handleJog` stops the motor and then puts `hasTarget` back. Only `test_actuator_manager.cpp:395` (manualDrive(0) itself) pins the behaviour.
- **Fix:** add sketch-dispatch tests that each set a T target on a Hall joint, send the zero line through the dispatch, run loop passes for more than 1 s, and assert `hasTarget` false and PWM 0. Leave a second joint's target live and assert it is kept. Cover:
  - `J<joint> 0` on the leader;
  - the same on a follower;
  - a B pair with 0;
  - the leader while the watchdog is latched.

### A4. Pin the C cut-short boundary (medium)

- Mutant C2 (`>= 100` changed to `> 100` in `isLoopActivityOlderThan`) survives, and the `>=` carries load on real hardware. If the stamp and the read start fall in the same millisecond, a typed C is dispatched exactly 100 ms after the stamp. With `>` it would get through as a bare C: the full six-leg SEEK and SWEEP.
- **Fix:** add a sketch-dispatch case with the last stamp exactly 100 ms before the C dispatch (refused) and one at 99 ms (accepted). Keep `>=`.

### A5. `single_joint_t.py --seek` aborts on an `ERR FWD` relay loss (medium)

- `wait_for_seek` raises on any `ERR ` line, and its finally sends H, which aborts the SEEK. SETUP and D10 say to log an overflow during C and carry on, and the GUI's `classify_notice` does exactly that.
- **Fix:**
  - skip, and log, lines where `is_relay_loss()` is true while waiting for the CAL ROBOT end;
  - in the target loop, stop at the first other ERR line, without sending further targets;
  - add tests for both.

## B. Should fix (minor, cheap)

- **B1.** A pairless cut B stop is not judged when another line is read in the same pass: `noteHostCommand` overwrites `lineLetter_`. At the top of `noteHostCommand`, judge a pending unjudged B or J line first, with the same stop, follower H and ERR line as `finishJogLine`. Test it with a split case whose tail and the next line land in one batch.
- **B2.** `start_keepalive_if_watchdog()` defaults to one try, while SETUP documents three. Make `WATCHDOG_QUERY_TRIES` the default.
- **B3.** The bench harness jogs without a keep-alive when no board answers C WDOG. Refuse unless an explicit old-firmware flag is given, as `single_joint_t` does.
- **B4.** A full set of superseded round-1 hexes passes every host gate (same tag, same file names). Show the commit token in the GUI and menu version line. Make acceptance step 0 require this round's commit token on all three boards, the sha256 check and the MANIFEST commit, for every tool.
- **B5 (A5 mutant).** No test shows the correction budget is reset when the target moves by the hold band or more. Add a test that spends the budget, moves the target, and checks that a small correction starts at once.

## C. Docs and report

- **The C1 push.** The gap is about 0.5 s from J to H against 0.75 s, a 0.25 s margin. It is not 0.7 s; 0.7 s is only the timeout cap.
- **A2's result.** It is 12 starts in 20 s (3, then one per 2 s), not "4 starts". The spring-back buzz drops from about 2.4 Hz to a permanent 0.5 Hz tick (PWM 59 or less, energised 11-20 %, no line). Record that tick as expected in SETUP and for stand tools.
- **After the budget is spent**, a held target with an error of 8-59 sits at PWM 0 for up to 2 s, and a target move of 8 or more re-arms it. Say so in SETUP and the stand driver's items. Creep of 20 edges/s leaves up to about 30 edges between refills. List "2 s refill vs creep under partial load" as an owner decision before partial-load holds.
- **A stand-tool checklist** in SETUP or DECISIONS §3:
  - C WDOG only after the first telemetry frame following a port-open reset;
  - one `WDOG <ROLE> on` per role, counted from lines after its own query;
  - up to 3 tries;
  - C KA for the whole session once the handshake passes; idle KA is free, and it must cover the whole C SEEK;
  - one write lock shared by every thread, one `write()` per whole line;
  - no V while a joint is live, and the KA paused from the V write until the VER reply plus 0.2 s;
  - `J<joint> 0` clears that joint's target, while a cut J stops the whole board with an ERR line.
- **DECISIONS corrections:**
  - the config.py pin lines are 32-33;
  - S0.3's "C needs every hip ≤ 535" is the laptop's rule; the firmware refuses only past 560;
  - D11's 100 ms delay applies to every chip except 0x6C, including 0x6A;
  - the hot-crawl range: one figure, 6-15 or 6-20;
  - make the runner's keep-alive need consistent with D1: it needs one before any live-target phase;
  - D3: a latched FRONT refuses only nonzero jogs, and J 0 and zero B pairs pass.
- **RAM.** Free RAM is a compile-time figure. State the base heap estimate (about 1 KB) plus fw3's about 182 B, and the first-flash check: watch for resets or garbled telemetry under C, keep-alive and V.
- **If A2's relay is done:** document that a refused C KA still reaches the followers.

## Gates and hexes

- The gates as before, with the new tests.
- New tagged hexes, `hallcal-<MMDD>` for the build day. If that is still 1130, the commit token tells the rounds apart, and B4 makes every tool check it.
- One fable·high review of this round's diff only.
- Commit this file as `firmware/fixround-outputs/hallcal-<MMDD>/HOST_REVIEW_2.md`.
- When done, SendMessage `DONE fw3 round 3` with the same sections as before.
- Don't merge, push or archive.

## Not this round

- The F1 hot crawl (open).
- The item 10 root fix.
- The D1-D9 owner defaults.
- The runner's keep-alive, which is another job.
