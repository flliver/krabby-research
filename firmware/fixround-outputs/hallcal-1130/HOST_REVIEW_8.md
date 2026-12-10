# REQ fw3: host review of round 8, and round 9 (host tools, tests and docs)

From the host, 2026-12-10. The host drafted this from its review of round 8. fable·high fact-checked it against 683360fe, with prototypes of the fix and the tests, and said "send with corrections". The host applied the corrections, and one of them led to one more host decision (item 2: K, V, 0 and 9 wait for a whole `H`). Then a prototype of items 1 and 2 (opus·high) and an adversarial check of item 2 (fable·high) re-checked the list. Both found item 2's rule sound, with no hazard, and said "send with corrections"; those corrections are applied too, almost all in item 2's tests. Every file:line below is at 683360fe.

**Base:** branch `feat/hall-calibration-end-detection-fw3` at **683360fe** (round 8, on 4092fc0a). The hexes were built from 4746dd19.

**Inputs:**
- **The review.** Five lenses ran on 683360fe: safety, spec, default path, mutation and tests. An adversarial verifier re-checked each finding.
  - **Seven of the eight findings were verified real, and one was refuted (S8-3).** Where a lens and the verifier disagree on severity, this list uses the verifier's.
  - The host's fact-check of this list found one more: **C3**, key 9 after a lost SPACE `H`.
  - Finding ids are the lenses' own. The safety and spec lenses both used S8-1, so the spec lens's is written "spec S8-1".
- **Scripts and stubs.** The probe and repro scripts are backed up under `/home/nickmagus/krabby/host-scratch-backup-20261208/fw3v6/`, written `$B` below:
  - `r8_safety/`, `r8_default_path/`, `r8_mutation/`, `r8_spec/`, `r8_tests/` and `r8_verify_*/`, next to round 7's `r7_*`;
  - `r9_check/`: the fact-check's prototypes in `proto/`, `scripts/live_after_short_h_then_9.py` and `scripts/r8_safety/menu_run_lost_h_9.py`.
  - `r9_recheck/`: the re-check's test prototypes, `proto/scratch_tests/` and `adv/tests/` (`test_r9_list_item2.py`, `test_r9_silent_extra.py` and `test_r9_once.py` are item 2's (b) to (h) as this list words them).

  The stubs are `$B/mutation/stub` (tkinter) and `$B/default_path/stub/zmq.py`. /tmp is wiped at boot, so copy what you use. `r8_safety/menu_run_lost_h.py` puts the /tmp `r8_safety` directory on `sys.path` for its helper module, so point it at your copy.
- **Python.** The reviewers ran `/home/nickmagus/krabby/fwtest-venv/bin/python`, masked with `$B/masked.sh`.
- **The host's gates on 683360fe** (`$B/gates8.sh`, masked, offline). They reproduce your DONE numbers:

| Gate | 683360fe | 4092fc0a |
|---|---|---|
| `make -C firmware test-native` | 50/50 | 50/50 |
| `tests/unit/firmware` | 2153 passed, 3 skipped, 2 errors | 2076 / 2 / 2 |
| `tests/unit/` | 225 failed, 5807 passed, 142 skipped, 593 errors; failure set (818 lines) identical | 225 / 5730 / 141 / 593 |
| `tests/integration/firmware` | 28 passed, 108 skipped, 4 errors | 28 / 108 / 4 |
| tk stub (`test_gui_calibration.py` + `test_battery_telemetry.py`) | 262 passed, 12 errors (the same 12 ids as 8593ccd0) | 254 passed, 12 errors |
| zmq stub | `test_fw3_round7_serial_sdk.py` 1 passed; the five round-8 files 76 passed | |
| HEAD's test files copied onto a copy of 4092fc0a; run the round-7 and round-8 files plus `test_gui_calibration.py`, 449 tests (zmq and tk stubs) | 56 failed, 381 passed, 12 errors: every item-5 test passes | |

- **Byte-identity at both commits:**
  - `firmware/arduino` is tree 980bf9d5 and `tests/native` is 0b6e1b15.
  - The hexes match MANIFEST (75bd0585 Rev 3, 19ee3b39 Rev 2).
  - HOST_REVIEW_7.md is byte-identical to the host's file (md5 580d53f1e7fb869cc5001258b2f908f9).
- Every reviewers' repro in round 8's gate 5 gives its fixed line at 683360fe.

**Verdict: round 8 is not accepted, on two mediums from the review and one from the fact-check. Round 9 is small.**

What holds:
- **Round 7's major is fixed on every path.**
  - The round-7 fuzzers at 683360fe all ended with 0 live latches:
    - `fuzz3` with ok,short, ok,raise and ok,short,raise (6000 each). 4092fc0a gave 416 with ok,short.
    - `fuzz2` 6000, also with lost lines (0 violations).
    - `fuzz_jog` all 6000. 4092fc0a gave 3.
  - **App level:** an enumeration drove the real `_hold_all`, `_jog_joint` and `_on_close` with the real JogHold and SDK. All 1,419,857 event sequences to depth 5 gave no violation (4092fc0a fails the same checker at depth 2).
  - **Real menu loop:** 7,680 scenarios gave 0 cases of `C WDOG`, `V`, `C` or `T` behind a jog or a Neutral that a lost `H` left live (4092fc0a: 2,111). The calibration-run case is item 2.
  - **Real threads:** 400 trials gave 0 nonzero `J` on stale frames (4092fc0a: 56 of 400).
  - **Real three-board sim:** PWM reached 0 within 0.16 s after a Hold All whose `H` write delivered 0 bytes, and after one that delivered 1 byte.
- **Items 2, 3, 4 and 6 hold.**
  - `close()` at any point in connect()'s wait writes nothing.
  - CAL lines all through the wait draw nothing before connect's own `H`.
  - The new failed notice is classified like the "H sent" one by every consumer.
  - No lock is nested.
- **The deviation is accepted.** A SPACE with a False `H` ends its pass with `continue`. It is safe and recorded in §16, and the spec-literal mutant fails 4 of the 11 `test_fw3_round8_menu.py` tests. It must stay pinned after item 2 (see there).
- **Mutants.** All 51 of your mutants reproduce as killed: the 28 for items 1-4 and 6, the 21 for item 5 (22 ids), and the two T7-4 runs. `docpins8.py` kills 17 of 17.
- **Repros and repeat runs.**
  - Every repro the gates did not run gives the fixed result.
  - `test_probe_menu_silent.py` still fails, as intended.
  - The round 6-8 SDK, jog-hold, menu and cwt files passed 184 of 184, three runs in a row.
  - The timing-sensitive set, including round 6's seven `_feed_at` tests, passed 3 of 3 pinned to one core with busy loops on it.
- **The spec items hold.**
  - All 7 items are done, clause by clause.
  - §15 is untouched, and the scope is clean.
  - The docs match the code, apart from the wording findings below.
- **The tests hold.**
  - No assertion was loosened.
  - The T7-1 rewrite kills R1 10 of 10, and kills the "gate only while `front_frame_monotonic` is None" mutant 10 of 10.
  - The new tests drive production code.

What fails:
- **S8-2 (medium).** After a Hold All whose `H` raised or came back short, the owed zero's "150 ms repeat" goes out 0 to 50 ms after it. Round 8 did not introduce the line: 4092fc0a has it on the raise path. But round 8 made this loop the stop path for the short `H`.
- **M8-1 (medium, a test gap).** The two lines the spec kept in the SPACE branch on a False `H` are not pinned: `cal_watch.stop()` and the hip-check arming.
- **C3 (medium, found by the fact-check).** After a lost SPACE `H` during a run, key 9 is not refused.
  - Its `C` goes out behind the live run, and the firmware answers `CAL ROBOT BUSY` and the run goes on.
  - The menu's run watch starts again, so no zero frame follows.
  - The `C` opened a new requested window, so the SDK's automatic `H` waits until about 2 s after the BUSY.
  - Measured: events `['cal', 'hold', 'cal', 'hold']`. With the real SDK, MOVE lines at +0.6, +1.2, +1.8 and +2.3 s drew nothing, and `~\nH\n` came at +2.4 s. Without the 9 it comes at the first MOVE (+0.3 s).
  - Firmware: `robot_calibration.h:172-179` prints BUSY and returns while a run is active.
- **Minors.**
  - S8-1: after a lost SPACE `H` during a run, `K`'s `C WDOG` and `V` go out on the next pass unrefused, and so does `0`'s `T` when every hall hip reads home. SETUP and the SPACE comment say the next pass stops what is driven first, which is false for a run.
  - spec S8-1: a short write can still deliver the `H` byte. The docs and logs say "no H reached the boards".
  - M8-2: the closed-port re-arm is unpinned.
  - M8-3: `on_press`'s freshness placement is unpinned.
  - T8-1: the DONE's count of failures at the base is incomplete.
- **S8-3 was refuted.** After an interrupted connect(), the automatic hold works inside what would have been the boot wait. That is what item 4 asked for, so there is no action.

## Scope

- **Change only these:**
  - `firmware/gui/jog_hold.py`: item 1's two lines (`:217` removed, `:231` changed), the comment beside them, and the docstrings.
  - `firmware/__main__.py`: item 2 only. That means the owed-`H` state, set and cleared in the SPACE branch; its refusal in the `K`, `V`, `0` and `9` branches, with its own once-per-press bookkeeping; one note constant; and the SPACE comment (item 3). Not `send_jog_frame`'s code and not the jog path. Its docstring may gain one sentence saying a refused key's pass calls it with no arguments.
  - `firmware/krabby_mcu.py`: one docstring and two log strings, no code.
  - `firmware/SETUP.md`.
  - `firmware/fixround-outputs/hallcal-1130/DECISIONS.md`: add §17.
  - `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_8.md`: new, this file byte-identical.
  - Tests under `tests/unit/firmware`:
    - new `test_fw3_round9_*.py` files;
    - in `test_fw3_round8_menu.py`, only `TestALostSpaceH`: its K, V and Neutral cases change as item 2 says, and item 2's new cases may go there;
    - in `test_fw3_round8_docs.py`, only the two pins item 3 re-points.

    `test_fw3_round8_jog_hold.py` does not change: copy its board-model case into a round-9 file.
- **Byte-identical to 683360fe:**
  - `firmware/arduino`, `tests/native`, the hexes, `MANIFEST.md`, `firmware/Makefile` and `bench/`;
  - `firmware/gui/app.py`, `firmware/gui/stm_adapter.py` and `hal/server/jetson/krabby_mcusdk.py`;
  - `HOST_REVIEW_5.md`, `HOST_REVIEW_6.md` and `HOST_REVIEW_7.md`.
- DECISIONS.md: add §17 at the end. Do not edit §16 or anything before it.

## Fix

### 1. The owed zero's repeat comes 0 to 50 ms after it, not 150 ms (S8-2 medium)

**Problem.**
- `_check_automatic_ends` reads `now = self._clock()` once, before the owed loop (`jog_hold.py:217`). It arms each repeat at `now + self._repeat_zero_delay_s` in the loop's `finally` (`:231`).
- After a Hold All whose `H` raised or came back short, the SDK marks the write torn (`_mark_torn`, `krabby_mcu.py:2039`). So the next write waits out `RESYNC_PAUSE_S = 0.15` s (`:512`) inside `_write_locked`, with the write lock held. That next write is the owed zero itself, or a keep-alive write the owed zero waits behind.
- The repeat is therefore already due when the owed zero's send returns. `tick()` reads its own `now` after the check (`:173`) and sends the repeat in the same call.
- In the GUI, `_jog_tick` reschedules itself every `JOG_TICK_MS = 50` ms (`app.py:836-840`), so the gap is one tick period at most.

**Measured.**
- With the real reader and keep-alive threads and the in-tree `_Board` (`$B/r8_safety/rt_short_h_gap.py <checkout> 0 1.2`), 18 of 18 runs gave `[(1.2, <short H>), (1.35, b'~\nJFLKL 0\n'), (1.35, b'JFLKL 0\n')]`.
- On the real three-board sim (`e2e_short_h.py <lib> 0`): `(1.458, b'~\nJFLHY 0\n')`, then `(1.458, b'JFLHY 0\n')`.
- With two owed joints on the rig's fake clock (`$B/r7_safety/s7_two_owed.py <checkout> one`), both repeats follow one 50 ms step later: zeros at 0.7, repeats at 0.75.
- With the Hold All click at a GUI tick phase of 0, 5, 25 or 45 ms (`$B/r8_verify_safety/rt_gap_phase.py <checkout> 0 1.2 <phase s>`), the repeat comes about 50 ms after the owed zero.
- With the clock read after the send, the fact-check measured 0.150 to 0.155 s, both plain and pinned to one core with two busy loops.

**The docs promise 150 ms.** So do SETUP.md:539 ("each with its 150 ms repeat"), the module docstring, and round 8's own rig line ("and again 150 ms later"). The rig's fake clock cannot show the gap, because there a send takes no time (`test_fw3_round8_jog_hold.py:55-58`).

**The consequence is reduced redundancy.** The second zero is there so that one lost line does not leave the joint driving. Back to back, it shares the first zero's fate for any loss on the wire or in the firmware.

**Fix.**
- In the owed loop's `finally`, arm the repeat at `self._clock() + self._repeat_zero_delay_s`. That reads the clock after that joint's send returned or raised, as `_stop` does (`:266`).
- Remove the now-unused `now = self._clock()` at `:217`.
- Keep the rest of the loop: every owed joint is paid in the same call, each repeat is armed even when its send raised, and the first error is re-raised after the loop.
- A joint pressed again before its repeat still cancels it.
- `_stop` and the owed loop are the only places that arm `_pending_zero`. Both must read the clock after the send.

**Tests.** Each must fail at 683360fe, or on the mutant it names, and pass with the fix. The fact-check's prototypes are in `$B/r9_check/proto/test_r9_item1.py`.
- **(a) Rig, deterministic.** Build a JogHold whose `send` advances the fake clock by 0.15 s before the line is recorded, on the first send after the Hold All, as the SDK's resync pause does.
  - FLKL is held. After `hold_all(_short)`, one tick sends the owed `FLKL 0`, and the repeat does NOT go out in that call.
  - The repeat goes out on the first tick at or after the owed zero's time + 0.15 s: `lines[1][0] >= lines[0][0] + 0.15 - 1e-6`.
  - At 683360fe both lines carry the same time.
- **(b) Two owed joints.** As in case (i): FLHL pending and FLKL held, then `hold_all(_short)`, and the first send advances the clock 0.15 s. Each joint's repeat comes at least 0.15 s after its own zero, and no repeat goes out in the paying call.
- **(c) A raising owed zero.** The first owed send advances the clock 0.15 s and then raises, as a write timeout does.
  - Its repeat is still armed, 0.15 s after the raise.
  - The second owed joint is still paid in the same call.
  - The error propagates.
- **(d) `_stop` keeps its timing.** A release whose zero's send advances the clock 0.15 s arms the repeat 0.15 s after that send returned. This passes at 683360fe. It is the test that kills mutant 3.
- **(e) Real time.** Copy the board-model case (`test_the_board_model_with_a_short_hold_all_ends_with_the_joint_stopped`, `test_fw3_round8_jog_hold.py:361`) into a round-9 file; it can import `_ShortHBoard`.
  - In the board's log, the first `JFLKL 0` after the short `H` and the next `JFLKL 0` are at least 0.10 s apart.
  - At 683360fe they are 0.050 to 0.052 s apart under pytest. With the fix the gap is 0.150 s, and load only widens it.
  - Keep the case's existing assertions.

**Mutation.** Each must be killed:
1. 683360fe's line: the repeat armed from a clock read before the loop.
2. The repeat armed from the clock read before each send, inside the loop.
3. `_stop`'s repeat armed from a clock read before its send.
4. The repeat armed only when the send did not raise.

Round 8's item 2 mutants on the owed loop stay killed. Re-express them where the text moved.

**Docs.**
- SETUP.md:539: after the whole sentence "Every owed zero goes out in the same tick, each with its 150 ms repeat, even when one zero's write raises (round 8, item 2).", add a sentence saying each repeat is timed from when that zero's write returned (round 9, item 1).
  - Do not insert it inside that sentence: round 8's pin "2 every owed zero" (`test_fw3_round8_docs.py:82`) quotes the sentence whole and does not change.
- Say the same in the module docstring.
- Pin both.

### 2. The menu after a lost SPACE `H`: K, V, 0 and 9 wait for a whole `H` (M8-1 medium, C3 medium, S8-1 minor)

**Problem.** At 683360fe a SPACE whose `H` answers False stops the menu's run watch and arms the hip check (`__main__.py:664-665`). It keeps `prev_jog` and `neutral_live`, prints the note, and ends its pass. The next pass then depends on the key held:
- **No key, FRONT fresh:** a whole zero frame goes out. It stops a jogged joint and Neutral, and aborts a run, since any `B` aborts one.
- **No key, FRONT silent:** the menu sends its one zero frame for a jogged joint or a live Neutral, and nothing for a run (`__main__.py:546-569`).
- **`K` or `V`:** the stop frame goes first for a jog or Neutral, then the `C WDOG` query or `V`. For a run no stop frame goes, and the query or `V` goes out behind it (S8-1).
- **`0`:** refused by the hip check, unless every hall hip reads home. Then its `T` goes out, behind a run too (S8-1).
- **`9`:** its `C` goes out behind the run, the firmware answers BUSY, the watch runs again, and the SDK's automatic `H` waits about 2 s (C3).

Separately, the two lines the spec kept are not pinned (M8-1). Three mutants survive all of `tests/unit/firmware` and `tests/integration/firmware`:
- (a) `if whole is not False: cal_watch.stop()`;
- (b) the hip check armed only when `whole is not False`;
- (c) both.

**The host's decision.** Stopping comes first, and nothing but a stop should go out while the `H` is lost.
- Keep `cal_watch.stop()` and the hip-check arming on a False `H`, as round 8 has them.
  - The watch must stop, because then the next pass (fresh frames) sends the whole zero frame that aborts a run.
  - The SDK's own stop is also there: `_write_hold` ended the live run before the write (`krabby_mcu.py:1488`) and dropped the requested window after the short write (`:1499`). So the SDK answers the run's next progress line with its own `~\nH\n`.
- Add one state to the menu: **an `H` is owed.**
  - A SPACE whose `H` answers False sets it.
  - A SPACE whose `H` answers anything else (True, or None from the STM adapter) clears it.
  - ESC and Ctrl-C still send `H` and quit, as now.
- While the state is set, `K`, `V`, `0` and `9` are refused.
  - Each prints, once per press, `Refused: the last Hold (H) did not go out whole. Press SPACE again first.` Make it a module constant.
    - Once per press means: a key held over several passes prints it once; released and pressed again, it prints again; a different refused key after it prints again. K's and 9's existing refusals track their last note in `refusal_note`, which a release does not reset, so this refusal needs its own bookkeeping.
    - The old note stays a literal inside its `print(...)`: round 8's pin at `test_fw3_round8_docs.py:126` quotes the call.
  - The refused key's pass then sends what an idle pass sends (`send_jog_frame()`, with no arguments) and debounces.
  - With fresh frames and no jog key held, that is the whole zero frame. It stops a jogged joint and Neutral, and aborts a run.
  - While FRONT is silent, it is the one zero frame for a jogged joint or a live Neutral, and nothing for a run.
  - No `C WDOG`, `V`, `T` or `C` goes out.
  - One path is slower than 683360fe, on purpose: a run, a lost `H`, FRONT silent, every hall hip reading home, then `0`. At 683360fe the `T` went out behind the run, and the one zero frame followed on release. Now nothing goes out, as with no key; the run ends at the next SPACE, at ESC, or at the zero frame when frames return. Record it in §17.
- Jog keys are not refused. A jog is a new intent, and its whole frame aborts a run. A jog key held together with a refused key keeps its frame.
- Nothing else changes:
  - SPACE's own pass still ends with `continue` (round 8's deviation);
  - an idle pass still sends the whole zero frame;
  - the SDK still answers a live run's next progress line with its own `H`.

**Tests.** Put them in a new `test_fw3_round9_menu.py`, or add them to `TestALostSpaceH`. Import `_HoldAnswerMcu`, `_after_first_hold` and `NOT_WHOLE` from `test_fw3_round8_menu.py`, and `_run_menu` and `_home_joints` from `test_main_menu_calibration.py`.
- FRONT is fresh (the fake's default) unless a case says otherwise. `m.fresh = False` in a step makes it silent.
- `_HoldAnswerMcu` has one fixed answer, so a case that needs a second answer sets `m.h_answer` in a step.
- A key "held to the end" stays down until the script ends. No idle pass follows it, so the frame seen is the refused pass's own. Where a case releases the key, the idle pass after it sends the whole zero frame whatever the refused pass did, and the case then proves nothing about the refused pass.
- **(a) A run, then idle.**
  - Setup: 9 starts a run, and the fake says `CAL ROBOT START ...`. SPACE answers False. Nothing is pressed after.
  - Expect: the note is printed once, and the first event after the hold is the whole zero frame (all 18 joints at 0).
  - This passes at 683360fe. It fails on mutant (a), whose events after the hold are only ESC's `H`.
- **(b) A run, then each of `K`, `V`, `0` and `9`** (parametrized).
  - Setup: SPACE answers False during the run. Then the key goes down and is held to the end.
  - Expect: the key is refused with the new note, printed once, and no query, `V`, `T` or `C` goes out. The first event after the hold is the whole zero frame.
  - For `0`, use `_home_joints()`, so that at 683360fe its `T` would go out.
  - Each case must fail at 683360fe. There, K sends the query, V sends `V`, 0 sends `T` and 9 sends a second `C`.
- **(c) A jogged joint, and a live Neutral.**
  - Setup: `q` held, or `0` held with `_home_joints()`. Then SPACE answers False, then `K` or `9`, held to the end.
  - Expect: the key is refused. The first event after the hold is the whole zero frame (all 18 joints at 0, not the one-joint stop frame `{"FLKL": 0}`), and no query or `C` follows.
  - Each case must fail at 683360fe, where the query or the `C` follows the stop frame.
  - With the key held to the end, (b) and (c) both kill mutant 9. Under it a run or a live Neutral gets no frame at all, and a jogged joint gets only the one-joint stop frame, so (c) must assert that the first event is the 18-joint frame.
- **(d) The state clears on a whole `H`.**
  - Setup: SPACE answers False. SPACE again answers True (and, in a second case, None); set `m.h_answer` in a step. Then `K`.
  - Expect: no refusal note, and K's own query goes out: two queries after the second hold, SPACE's own re-check and then K's.
  - This passes at 683360fe. It fails on mutant 2, on mutant 3 (the None case) and on mutant 4 (the True case).
  - A test that only looks for a query after the second hold passes on all three, because SPACE's own re-check sends one.
- **(e) A jog key still works.**
  - Setup: SPACE answers False, then a jog key.
  - Expect: its frame goes out.
  - This passes at 683360fe and fails on a mutant that refuses jogs.
- **(f) Silence after the lost `H`: a jogged joint, and a live Neutral.**
  - Setup: `q` held, or `0` held with `_home_joints()`. SPACE answers False. On the next pass FRONT goes silent (`m.fresh = False`), with no key, and with each of `K`, `V`, `0` and `9` held to the end (parametrized).
  - Expect: exactly one jog frame after the hold, the whole zero frame, and no query, `V`, `T` or `C`. With a key, the refusal note is printed once.
  - The no-key cases pass at 683360fe; every key case fails there.
- **(g) Silence after the lost `H`: a run.**
  - Setup: as (b), with no key as well, but FRONT goes silent as the key goes down, stays silent one more pass, then comes back. The key stays down.
  - Expect: nothing at all goes out while FRONT is silent. The first event after frames return is the whole zero frame. No query, `V`, `T` or `C`.
  - Each key case fails at 683360fe.
- **(h) Once per press.**
  - Setup: SPACE answers False. Then:
    - a refused key is held for three passes (each of `K`, `V`, `0` and `9`);
    - in a second case, it is pressed, released and pressed again;
    - in a third, a different refused key follows it (for example K then V, K then 9, 9 then K, V then K, 0 then K, 9 then V).
  - Expect: the note once, twice and twice.
  - At 683360fe no such note exists, so every case fails there. The second and third cases also fail on an implementation that reuses `refusal_note`, as K's and 9's existing refusals do.

**Round 8's `TestALostSpaceH`.**
- `test_the_jogged_joint_stops_before_the_next_query[k]` and `[v]`: both assertions change.
  - The first, `after[0] == ("jog", {"FLKL": 0})` (`:61`), expects the one-joint stop frame that K's and V's `only_if_needed` call sent. A refused key's pass now sends the idle frame, so `after[0]` is the whole zero frame (all 18 joints at 0).
  - The last becomes: the refusal note is printed, and no query or `V` goes out.
  - Do not keep the first assertion. The only code that keeps it is mutant 9.
- `test_a_live_neutral_stops_with_a_whole_zero_frame_before_the_query`: only its last assertion changes, the same way.
- A test may be renamed or moved into the round-9 file, but none is deleted.
- `test_the_note_is_printed`, `test_silence_after_it_gets_one_whole_zero_frame` and `test_a_whole_or_unknown_h_keeps_todays_path` do not change.

**Mutation.** Each must be killed:
1. the state never set;
2. the state never cleared;
3. the state cleared by True only (not None);
4. the state also set by a whole `H`;
5-8. the refusal removed from `K`, from `V`, from `0` and from `9`, one mutant each;
9. the refused pass sending `send_jog_frame(only_if_needed=True)` in place of the idle frame. (b) and (c), with the key held to the end, and the changed `[k]` and `[v]` kill it;
10. jog keys refused while the state is set;
11. `if whole is not False: cal_watch.stop()` (M8-1's mutant a);
12. round 8's spec-literal mutant: no `continue` after the note, so the same pass falls through to the re-check. Test (a) kills it;
13. a False `H` also clears `neutral_live` (round 8's host mutant `H-menu-space-clears-neutral-keeps-prevjog`). At 683360fe the Neutral case killed it through the stop frame before the query. Under item 2 only (f)'s silent Neutral cases see it;
14. the refused pass writing a whole zero frame itself, in place of calling `send_jog_frame()`. (f) and (g) kill it;
15. the refusal note tracked in `refusal_note` (K, V and 9) and `neutral_note` (0), as the existing refusals are. (h) kills it.

M8-1's mutant (b), the hip check armed only on a whole `H`, becomes equivalent. No `0` goes out until a whole `H`, and that `H` arms the check again. Record this in §17 and do not require a kill. M8-1's mutant (c), both lines gated, is killed by test (a), as mutant 11 is.

### 3. Docs: what a lost `H` does (S8-1 minor, spec S8-1 minor, item 2)

**(i) SETUP.md:251.** Replace the text that runs from "and leaves the joints as they were" to "a silent FRONT gets the one zero frame)". It is wrong in two ways:
- A short write can still deliver the `H` byte: 1 byte of `H\n`, or 3 of `~\nH\n`. The firmware acts on a lone `H` (`arduino.ino:775-780`). So "the `H` changed nothing on the boards" is false in that case.
- For a calibration run it says nothing true about the next pass.

The new text must say:
- the `H` may not have reached the boards, and the menu treats it as lost;
- that SPACE sends nothing more in its pass (no `C WDOG`);
- until a later SPACE's `H` goes out whole, `K`, `V`, `0` and `9` are refused with the new note, and their pass sends only what an idle pass sends. Jog keys and ESC work as usual (round 9, item 2);
- with FRONT's frames fresh and no jog key held, the next pass with no key, or with a refused key, sends a whole zero frame. It stops a jogged joint and Neutral and aborts a calibration run;
- while FRONT is silent, the menu sends its one zero frame for a jogged joint or a live Neutral, and nothing for a run;
- a run is also stopped by the SDK, which answers the run's next progress line, when it arrives, with its own `H`.

Keep the note's exact text, `Hold (H) did not go out whole. Press SPACE again.`. Keep the start of the bullet up to and including "says so (`Hold (H) did not go out whole. Press SPACE again.`)".

**(ii) The comment at `__main__.py:667-672`.** Make it match item 2 and (i).

**(iii) The wording "no H reached the boards" and "no H was written".** Change it to "the H may not have reached the boards" in:
- `krabby_mcu.py:2140`, the `send_command_joints_hold` docstring. Keep "no H was written" for the closed port only.
- `:2153` and `:1465`, the two error logs.
- `jog_hold.py:153`, the `hold_all` docstring.

Leave these as they are:
- DECISIONS §16's reading "the boards got no `H`" stays as written; §17 corrects it.
- HOST_REVIEW_7.md:101 has the host's own loose wording ("since the H changed nothing on the boards"). It stays byte-identical, and §17 notes the correction.
- Test comments that use the phrase may stay where the case writes 0 bytes, since there the phrase is true.

**Pins.**
- Pin the new SETUP text: the lost-`H` part, the refusal and its note, and the run part.
- Pin the new log text.
- Pin that "changed nothing on the boards" is gone from SETUP.md and from `__main__.py`.
- Round 8's pins "1 SPACE short" (`test_fw3_round8_docs.py:77`) and "1 SPACE no query" (`:78`) both quote the text that (i) replaces. Re-point both at the new text, and keep `:77`'s opening as (i) keeps it. No other round-8 pin changes.

**Mutation.** Run doc mutants as round 8 did: restoring each old clause must fail its pin.

### 4. Two small test pins (M8-2 minor, M8-3 minor; tests only)

The fact-check's prototypes are in `$B/r9_check/proto/test_r9_item4.py`.

- **(a) M8-2, the closed-port re-arm.**
  - Setup: a closed port; `_on_cal_line(START)` at t, then a matching `MOVE` at t + 0.5 s, inside `AUTO_HOLD_REARM_S`.
  - Expect: `auto_hold_count` stays 1, and there is one failed notice.
  - This kills `self._last_auto_hold_at = None` in `_automatic_hold`'s closed-port branch (`krabby_mcu.py:1456-1457`).
- **(b) M8-3, `on_press` checks freshness before the missed-release `_stop`.**
  - Setup: script `frames_fresh` so that `_check_automatic_ends` reads True and `on_press`'s own read gets False, with FLKL held.
  - Expect: `on_press("FRKL", 200)` returns False, nothing goes out, and FLKL stays the active hold. The next tick ends it the stale way.
  - This kills the freshness test moved after the missed-release `_stop`.

### 5. Reporting (T8-1 minor)

- In the DONE, give the test set behind every count.
- Run the check "HEAD's tests on a copy of 683360fe" over all of HEAD's `tests/unit/firmware/*.py`, the doc tests included. Report the doc-pin failures apart from the rest.
- Round 8's "33 failed" was right for your 16-file set, but its parenthesis said "HEAD's test files". On the host's 449-test set the count is 56: the same 33 plus 23 doc pins, which the spec requires to fail.

## Gates

1. **Baselines.** Before the first edit, build native, then run gate 2's suites at 683360fe. They must match the table above.
2. **Native first.**
   - Configure `tests/native/firmware` into `build/native-firmware-tests` with the FETCHCONTENT dirs, and run `make -C firmware test-native` as `$B/gates8.sh` does. Run it masked with `$B/masked.sh`. The script's `B` points at the /tmp scratch, so set it to your copy.
   - Result: **50/50**.
   - Then the Python suites, masked and offline:
     - `tests/unit/firmware`: 2153 passed plus the new tests, 3 skipped, 2 errors;
     - `tests/unit/`: a failure set identical to 683360fe's (818 lines);
     - `tests/integration/firmware`: 28 passed, 108 skipped, 4 errors.
3. **tk stub.** Run `test_gui_calibration.py` and `test_battery_telemetry.py` with `$B/mutation/stub` at 8593ccd0, 683360fe and HEAD. HEAD gives the same 12 `TestCalibrateDialog*` errors, and 0 failed.
4. **zmq stub** (`$B/default_path/stub/zmq.py`), at HEAD: `test_fw3_round7_serial_sdk.py`, the five round-8 files and the new round-9 files pass.
5. **Repros against HEAD.** Do not commit them. Report each result line. Copy each script's whole directory.
   - **`$B/r8_safety/rt_short_h_gap.py <checkout> 0 1.2`:** the owed `JFLKL 0` and its repeat are at least 0.10 s apart in 3 of 3 runs. `$B/r8_verify_safety/rt_gap_phase.py <checkout> 0 1.2 <phase>`, with phase 0, 0.005, 0.025 and 0.045 (seconds), gives the same.
   - **`$B/r8_safety/e2e_short_h.py <lib> 0` and `<lib> 1`** (needs `PYTHONPATH=<checkout>`): PWM 0. In the `wire from Hold All on` line, the second `JFLHY 0` comes at least 0.10 s after the first. lib = `<checkout>/build/native-firmware-tests/krabby_sim_host/libkrabby_host.so`.
   - **`s7_two_owed.py <checkout> one` and `<checkout> two`.** Run them from your copy of `r7_safety/`, with the tk stub on `PYTHONPATH`. The RESULT line ends `{'FLHL': 0, 'FLKL': 0}`. The times are on the `wire after Hold All` line, on the rig's fake clock, so report that line too.
     - `one`: both zeros at 0.7, both repeats at 0.85.
     - `two`: FLHL's zero is the `(0.7, b'', 'raise')` entry and its repeat is at 0.9; FLKL's zero is at 0.85 and its repeat at 1.0.
   - **`$B/r8_safety/menu_run_lost_h.py <checkout>`.** At HEAD, after the lost `H`, K, V and 0 send no query, `V` or `T`, and the first event is the whole zero frame. At 683360fe they were `['hold', 'query', ...]`, `['hold', 'V', ...]` and `['hold', 'T', ...]`. For key 9, run `$B/r9_check/scripts/r8_safety/menu_run_lost_h_9.py <checkout>` (point its `sys.path` line at your copy): no second `C`.
   - **`$B/r8_safety/live_after_short_h.py <checkout>` and `$B/r9_check/scripts/live_after_short_h_then_9.py <checkout>`:** the SDK side is unchanged (these call the SDK directly, not the menu).
   - **Round 8's gate-5 list** must give the same fixed lines:
     - the `s7_*` scripts;
     - `test_s7_findings.py`;
     - `repro_stale_jog.py` and `e2e_jog_stale.py` (both need `PYTHONPATH=<checkout>`);
     - `race_m8.py gilrelease 400`.
6. **Byte-identical.**
   - `git diff --stat 683360fe HEAD --` over the scope's byte-identical list prints nothing.
   - `git rev-parse` gives 980bf9d5 for `firmware/arduino` and 0b6e1b15 for `tests/native`.
   - The hexes match MANIFEST.
   - HOST_REVIEW_7.md's md5 is still 580d53f1e7fb869cc5001258b2f908f9.
7. **Mutation.**
   - Items 1 to 4 name their mutants.
   - Round 8's item 1 and 2 mutants that touch `hold_all`, the owed loop or the SPACE branch stay killed. Re-express them where the text moved. Under item 2, round 8's `H-menu-space-clears-neutral-keeps-prevjog` is killed only by item 2's (f) (mutant 13).
   - Run each mutant in a scratch copy, never committed, and report killed or survived. A nonzero exit counts as killed only when the same tests pass on the unmutated copy.
8. **Not run here:** the Tk wiring on real tk, the serial_sdk tests on real zmq, and the isaacsim-marked tests. Give the reason for each.

## Commit and report

- Commit as you go on `feat/hall-calibration-end-detection-fw3`. Do not merge, push or archive.
- Commit this file byte-identical as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_8.md`.
- Add DECISIONS.md §17, "Host review 8 (HOST_REVIEW_8.md, on 683360fe) and what round 9 did", with one row per item as §16 has. Do not edit §16. §17 must:
  - record item 2's decision, its one slower path (a run, a lost `H`, FRONT silent, hips home, then `0`) and M8-1(b)'s equivalence;
  - note that §16's deviation sentence "`K`, `V`, `0` and `9` send the stop frame first" is replaced by item 2;
  - correct §16's "the boards got no `H`" reading;
  - note that HOST_REVIEW_7's "changed nothing on the boards" was the host's wording.
- No new hexes. MANIFEST.md is unchanged.
- When you finish, SendMessage the host (`local_2285e09e-626d-4483-9a70-ab471bcf8514`) `DONE fw3 round 9 <HEAD>`. Include:
  - per item, the tests and the mutants killed or survived;
  - the gate numbers against the baselines, each with its test set;
  - the three tk-stub failure sets;
  - the zmq-stub runs;
  - the repro result lines;
  - the "not run here" list.
- Nothing touches hardware: no serial port, no flashing. No downloads or installs.

## Not this round

- **S8-3 (refuted).** After an interrupted connect(), the automatic hold works again at once. Item 4 asked for this. What connect() does with the port and the reader on an exception exit is unchanged.
- **`single_joint_t` and the other callers that ignore the `H`'s answer** (ESC at `__main__.py:645`, Ctrl-C at `:848`, `single_joint_t` at `:349` and `:427`, the Isaac loop, bench). Round 8 did not change them, and this round does not either.
- **The seven round-6 `_feed_at` tests (T7-4's residue).** They passed 3 of 3 under real load, pinned to one core. No change.
- **Everything under round 8's "Not this round" stays there:**
  - M7-7's three survivors.
  - S-7: no change to `decode_win32_keys` until the laptop has checked `msvcrt.kbhit()` after a prefix.
  - H6.
  - The firmware findings: C2's HOME repeat, LL-1, LL-5, the BC-8 fixes 1-4, F7's limiter, F12's `wdt_` and F13's crawl rule.
  - The runner's fw3 port (FW3C-*).
  - The isaacsim-marked runs.
  - The note on a jog key pressed during the menu's own calibration while FRONT is silent.
  - The unchanged rules, which are Nick's: item 8's rule that a hip with no position does not block the guard, menu key 9's bare C at 128, and the refill decision.
