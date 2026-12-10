# REQ fw3: host review of round 7, and round 8 (host tools, tests and docs)

From the host, 2026-12-09. Drafted by opus·high from the host's decisions, fact-checked against 4092fc0a by fable·high ("send with corrections"); the host applied the corrections and made one more decision (item 1, the menu's SPACE). Every file:line below is at 4092fc0a.

**Base:** branch `feat/hall-calibration-end-detection-fw3` at **4092fc0a** (round 7, on 62e60739). The hexes were built from 4746dd19.

**Inputs:**
- **The review.** Five lenses ran on 4092fc0a: safety, spec, default path, mutation and tests. An adversarial verifier re-checked each finding. **All 23 findings were verified real.** Where a lens and the verifier disagree on severity, this list uses the verifier's, and the host settled S7-1 as major.
  - Finding ids are the lenses' own. The safety and spec lenses both used S7-1 to S7-4, so the spec lens's are written "spec S7-2", "spec S7-3" and "spec S7-4". Duplicates are merged: S7-1 = spec S7-1 = D7-2; S7-3 = D7-1 = M7-2; M7-4 = T7-1; T7-3 = spec S7-3.
  - The probe and repro scripts are backed up under `/home/nickmagus/krabby/host-scratch-backup-20261208/fw3v6/`, written `$B` below: `r7_safety/`, `r7_default_path/` (`probes/`, and `repros/`, the round-6 repros adapted to `hold_epoch`), `r7_mutation/`, `r7_tests/`, `r7_spec/probes/`, `r7_verify_default_path/`, `r7_verify_mutation/probes/` and `r7_verify_tests/`. The stubs are `$B/mutation/stub` (tkinter) and `$B/default_path/stub/zmq.py`. /tmp is wiped at boot, so copy what you use.
  - The reviewers ran Python as `/home/nickmagus/krabby/fwtest-venv/bin/python`, masked with `$B/masked.sh`.
- **The host's gates on 4092fc0a** (`$B/gates7.sh`, masked, offline). They reproduce your DONE numbers exactly:

| Gate | 4092fc0a | 62e60739 |
|---|---|---|
| `make -C firmware test-native` | 50/50 | 50/50 |
| `tests/unit/firmware` | 2076 passed, 2 skipped, 2 errors | 1913 / 2 / 2 |
| `tests/unit/` | 225 failed, 5730 passed, 141 skipped, 593 errors; failure set (818 lines) identical | 225 / 5567 / 141 / 593 |
| `tests/integration/firmware` | 28 passed, 108 skipped, 4 errors | 28 / 107 / 4 |
| tk stub (`test_gui_calibration.py` + `test_battery_telemetry.py`) | 254 passed, 12 errors (the same 12 ids as 8593ccd0) | 99 failed, 145 passed, 12 errors |
| zmq stub (`test_fw3_round7_serial_sdk.py`) | 1 passed in 0.59 s | 1 failed in 18.53 s |

  - Byte-identity: `firmware/arduino` is tree 980bf9d5 and `tests/native` is 0b6e1b15 at both commits. The hexes match MANIFEST (75bd0585 Rev 3, 19ee3b39 Rev 2). HOST_REVIEW_6.md is byte-identical (md5 d9cc7b169db92660a2da65fdbf88c908).

**Verdict: round 7 is not accepted.**

What holds:
- **Round 6's critical is fixed on every path without a write fault.** 12,000 random no-fault episodes ended with no live latch. The real three-board firmware with 0.9 s and 1.3 s gaps ends at PWM 0. 6,000 episodes with Hold All or the automatic H raising ended with no live latch.
- **The hold epoch (item 5) holds:** 0 nonzero J after an H in 300 and in 400 real-thread trials.
- Items 2, 3, 4, 6, 7 and 11 hold in the probes and by code reading. Item 10 holds on every exit of connect() except an exception inside its wait (S7-4). The lock order is clean.
- Every round-6 repro gives the result line your DONE report claims. `test_probe_menu_silent.py` fails as intended.
- Scope and byte-identity are clean. §14 is untouched, and nothing from "Not this round" was done.
- All 39 of your mutants reproduce as killed, apart from E5, which is equivalent. Every round-7 test file passed 3 runs out of 3.

What fails:
- **One major (S7-1).** A Hold All whose H write comes back short, with no exception, ends the jog hold, owes nothing and shows no note. The joint keeps driving while the keep-alive feeds the watchdog.
- **Two regressions against 62e60739 (medium).** A press in the same tick period as an H goes out on stale frames (S7-2). An exception inside connect()'s wait leaves the automatic hold off for good (S7-4).
- **A double fault (medium, S7-3).** With two zeros owed, a failed first owed zero drops the second, and the dropped one is the joint that was held.
- **Test gaps (medium).** Mutants of rules round 7 states survive: the epoch counter outside the lock, the hold_all unpaid zeros, "the H wins over stale", the connect-wait ready flag, connect_while_ticking's failure paths, and four smaller ones. One test seldom tests what it is named for (T7-1), and two stated behaviours have no behaviour test (T7-2, T7-3).
- Minors: the automatic hold's retry comment and notice (S7-5), two docs (spec S7-2), and three test details.

## Scope

- **Host tools, tests and docs.** Expected files:
  - `firmware/krabby_mcu.py`, `firmware/gui/jog_hold.py`, `firmware/gui/app.py`;
  - `firmware/SETUP.md` and `firmware/fixround-outputs/hallcal-1130/DECISIONS.md`;
  - `firmware/__main__.py`: the SPACE branch only (item 1);
  - new: `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_7.md`.
  - `firmware/scripts/single_joint_t.py`, `firmware/sim/connect_while_ticking.py` and `hal/server/isaac/firmware_serial_loop.py` are not expected to change: round 8 changes no behaviour there.
- **Tests.** New tests go in `tests/unit/firmware/test_fw3_round8_*.py`. Existing tests that change are updated, not deleted. These are expected to change:
  - `test_fw3_round7_jog_hold.py` (item 5, T7-5), `test_fw3_round7_sdk.py` (item 5, T7-1 and T7-4), `test_fw3_round7_menu_silent.py` (spec S7-4);
  - `test_gui_calibration.py` (items 1 and 5);
  - `test_main_menu_calibration.py`, only if the fake SDK's `send_command_joints_hold` (`:192`) needs a configurable return for item 1's menu tests;
  - `test_fw3_round7_docs.py`, and `test_fw3_round7_tk_wiring.py` where item 1 changes a pinned line;
  - possibly `test_fw3_round6_docs.py` (the notice pin at `:115`, item 6) and `test_fw3_round6_sdk.py` (if you change `_feed_at`, item 5).
- **Byte-identical to 4092fc0a:**
  - `firmware/arduino/` and `tests/native/`;
  - every `.hex` and `hallcal-1130/MANIFEST.md`;
  - `firmware/Makefile` and `bench/`;
  - `firmware/gui/stm_adapter.py` and `hal/server/jetson/krabby_mcusdk.py`;
  - `hallcal-1130/HOST_REVIEW_5.md` and `hallcal-1130/HOST_REVIEW_6.md`.
- **No new hexes.**
- **Wire:** no new command. The only new bytes are still `~\n`.
- **No Isaac launch this round.** The host runs the isaacsim-marked tests later.
- **Stubs stay outside the repo and are never committed.** Tk and zmq are missing from the test venv (`fwtest-venv`; pyzmq is now in the Isaac venv only); list what the stubs cover under "not run here".

## Fix

### 1. A Hold All whose H comes back short leaves its joint driving (S7-1 major; same as spec S7-1 and D7-2)

**Problem.**
- **The SDK drops the result.** `_write_locked` returns False on a short count (`firmware/krabby_mcu.py:1996-2002`). `_write_hold` then returns False, leaves `hold_count` alone and drops the window (`:1447-1473`). `send_command_joints_hold` discards that bool and returns None (`:2108-2118`).
- **JogHold sees success.** `JogHold.hold_all` ends every hold first (`firmware/gui/jog_hold.py:150`). It owes zeros only under `except BaseException` (`:151-157`). So a short H owes nothing.
- **The GUI sees success too.** `_hold_all` (`firmware/gui/app.py:1232-1256`) shows no note, clears `_cal_awaiting_end` and arms the hip check (`:1247-1249`). The later release finds no hold and sends nothing. `_on_close` retries only on an exception (`:1481-1489`).
- **The same silent success covers a Hold All with no jog hold active.** A live Neutral T target stays, and nothing retries it; only the new note will tell the operator. (A run is covered: the dropped window draws the automatic hold at the run's next line.)
- **Repro, app level** (`$B/r7_safety/s7_short_h.py`: real `_hold_all`, `_jog_joint`, JogHold and SDK; board model):
  - `short0 held`: `after Hold All: hold_count 0 active None owed [] notes shown []`, then `keep-alives after Hold All: 50  watchdog tripped: False  H lines the board saw: 0`, then `RESULT drive 5 s after Hold All and release: {'FLKL': -200}`.
  - `short0 owed` (a stale-end zero lost on the wire first): also `{'FLKL': -200}`.
  - Control `raise0 held`: owed `['FLKL']`, the "Hold (H) failed" note, drive `{'FLKL': 0}`.
- **Repro, real time** (`$B/r7_safety/s7_short_h_realtime.py . short`, the in-tree `_Board` with real reader and keep-alive threads): `[short] RESULT 5 s after Hold All: drive {'FLKL': -200}  watchdog tripped False  keep-alives since 50`.
- **Random runs** (`$B/r7_safety/fuzz3.py <checkout> ok,short 6000`): 416 of 6000 episodes end with a live latch, every one after a short Hold All. With `ok,raise`: 0.
- **Against round 7's spec.** Item 1's rule: a hold that ends without a `J<name> 0` and without an H written by this process owes a zero. Item 5: a short H moves nothing, "the GUI's hold then stays active". Only the raise case was built. 62e60739 ends the same way, so this is not a regression; 8593ccd0 always sent `J<name> 0` on release.
- **How rare.** pyserial 3.5 returns a short count with no exception only for a cancelled or aborted write: `serialwin32.py:321-323` (`ERROR_OPERATION_ABORTED`) and `serialposix.py:631-634` (`cancel_write`). The SDK opens with `write_timeout` 0.5 (`firmware/mcu_port.py:35-41`), and a timeout raises on both platforms. Nothing in-tree cancels a write. **The trigger is rare, but the consequence is the critical class:** a joint left driving while the keep-alive feeds the watchdog, and the operator believes Hold All worked.
- **Which short counts lose the H.** The firmware runs a lone `H` byte (`arduino.ino:775-780`). Only 0 bytes of `H\n`, or 0 to 2 of `~\nH\n`, lose it.

**Fix.**
- **`send_command_joints_hold()` returns `_write_hold()`'s bool:** True only for a whole H.
  - A short H returns False and does not raise. A raising write still raises.
  - With the port closed it returns False: no H was written.
  - Log `CMD -> H` only on True. On False, log at error level that the H did not go out whole.
- **`JogHold.hold_all(write_h)` treats a False return exactly like a raise.** The held joint and every unpaid zero (pending or owed) become owed.
  - It returns `write_h()`'s value unchanged: False, True or None. `_hold_all` and `_on_close` test `is False`.
  - Only `False` counts as failed. `None` counts as whole: the STM adapter's own `send_command_joints_hold` returns None (`stm_adapter.py:177-181`, unchanged), and so do test fakes and `Mock` side effects. A `bool(result)` anywhere on this path would show "Hold (H) failed" on every STM Hold All.
- **`_hold_all` treats False like the exception.** It logs, shows the same note ("Hold (H) failed: ... Press Hold All again."), and returns. It does not clear `_cal_awaiting_end`, arm the hip check or start the re-check.
- **`_on_close` makes its second H attempt on False too**, as it does on an exception.
- **The menu's SPACE acts on False too** (`firmware/__main__.py:656-667`; a host decision, because the check found that the menu could not safely ignore it).
  - **Today** SPACE sets `prev_jog = {}` and clears `neutral_live` (`:666-667`) whether or not the H went out.
  - **With fresh frames**, a normal pass then writes a whole 18-joint frame (`send_jog_frame()`, `:833`; `:630`), all zeros unless a jog key is held. That stops every jog and clears every T target.
  - **But a pass taken first by K, V, 0 or 9 writes nothing.** Its `send_jog_frame(only_if_needed=...)` finds nothing to stop (`prev_jog` is empty and `neutral_live` cleared, `:616-619`). So after a lost H, the C WDOG query, the V, Neutral's T or the C goes out behind a joint that is still driven. That breaks round 4's S3-1 ("V never goes behind a live joint", `:802`), and the keep-alive stays fed while the key is held.
  - **While FRONT is silent**, the silent branch sees `prev_jog` empty (`:560`) and writes nothing. The joint stops only when an armed fw3 board trips, or at the first fresh pass's whole frame.
  - **Fix.** On a False return, SPACE leaves `prev_jog` and `neutral_live` as they were, since the H changed nothing on the boards. It then prints a note, for example "Hold (H) did not go out whole. Press SPACE again." The next pass's existing logic then stops the live joint:
    - the K, V, 0 and 9 paths send the stop frame first;
    - the silent branch sends its one whole zero frame.
  - **The rest of the SPACE branch is unchanged:** `cal_watch.stop()` and the hip check armed. Both are the safe side: during a run, the dropped window draws the automatic hold at the run's next line. True and None (an STM adapter) keep today's path.
- **Other callers may ignore the return.** Why each is safe:
  - **connect()'s H** (`krabby_mcu.py:1237`). This process has driven no joint yet. A board latched by its watchdog stays latched and refuses T, jogs and C until an H reaches it (`host_watchdog.h:17-22`). A run that is going draws the automatic hold at its next matching line: the window was dropped and the ready flag is True by then. The next write carries `~\n`.
  - **The menu's ESC and Ctrl-C** (`:639-646`, `:837-838`). There is no next frame: the loop ends, and the `finally` calls `mcu.close()` (`:843`), which stops the keep-alive (`krabby_mcu.py:2123-2125`). Nothing more is written, so an armed fw3 board trips 750 ms later (`host_watchdog.h:35`, `:38`: enabled by default, 750 ms).
  - **single_joint_t's `finally` H and its Ctrl-C H** (`firmware/scripts/single_joint_t.py:349`, `:427`). `main()`'s `finally` closes the SDK (`:430-431`) and the script ends, so the keep-alive stops and the watchdog stops an armed joint. With `--allow-old-firmware` there is no watchdog; a T target then stays, as it always did there.
  - **The Isaac serial_sdk loop** (`hal/server/isaac/firmware_serial_loop.py:57-58`). It is the sim, and every HAL command with no active joint sends H again.
  - **The bench harness** (`bench/krabby_bench/_harness.py:483-485`). It sends H, then `close()`, so the watchdog covers it as for single_joint_t. `bench/` is byte-identical this round.
  - **On a board with no watchdog (old firmware)**, a lost H leaves the last jog or T target in force on the connect, ESC, Ctrl-C and single_joint_t paths, as it always did. Round 8 does not change that.
- **Docs.**
  - The jog_hold docstring (`jog_hold.py:21-22`) and `hold_all`'s docstring (`:143-147`): "raised or came back short".
  - `send_command_joints_hold`'s docstring: it returns True only for a whole H.
  - `SETUP.md:539`: "a Hold All whose `H` write raised or came back short owes the held joint's zero", and close tries the `H` twice on either. Pin the new sentence.
  - `SETUP.md:251` (the menu's keys: "SPACE sends `H` without quitting ..."): add that a SPACE whose `H` did not go out whole says so and leaves the joints as they were, so press SPACE again. Pin it.

**Test** (`test_fw3_round8_*.py` and `test_gui_calibration.py`; each must fail at 4092fc0a, except the keeps: the None/True rig case, the raising-write SDK case and the Mock GUI case).
- **Rig level.**
  - Press FLKL, then `hold_all` with a `write_h` that returns False: it returns False, `active` is None and `owed_zero_joints == ['FLKL']`. On the next fresh tick `FLKL 0` goes out, and again 150 ms later.
  - (i) Release FLHL (its repeat pending), press FLKL within 150 ms, then `hold_all` returning False: `owed_zero_joints == ['FLHL', 'FLKL']`.
  - (ii) Release FLHL (pending), press FRKL, go stale and tick (FRKL owed, FLHL still pending, nothing held), then `hold_all` returning False: `owed_zero_joints == ['FLHL', 'FRKL']`.
  - A hold active and a zero owed at once cannot be reached through JogHold's API (every entry point runs `_check_automatic_ends()` first), so no case needs it; do not poke `_owed`.
  - Keep: `write_h` returning None, and returning True: nothing is owed and nothing is sent. `hold_all(lambda: None)` returns a value that is not False.
- **SDK.** A whole H returns True. A short H returns False: count 0, and a cut `~\nH\n` with a resync pending (as `$B/r7_spec/probes/probe_short_h.py` does). A closed port returns False. A raising write raises. `hold_count` moves only on True.
- **The SDK and JogHold together:** `$B/r7_safety/test_s7_findings.py::test_s7_1` as a committed test.
- **GUI** (fake ttk, in `test_gui_calibration.py`).
  - `_hold_all` whose `send_command_joints_hold` returns False shows the "Hold (H) failed ... Press Hold All again" note, leaves `_cal_awaiting_end` as it was and arms no hip check. Run it twice: with FLKL held, and with no jog hold active.
  - `_hold_all` with the real `JogHold` (not `_FakeJogHold`, `test_gui_calibration.py:649-651`) and a `send_command_joints_hold` that returns None: no note, `_cal_awaiting_end` cleared, hip check armed.
  - Keep: the same with a `Mock` (and a side effect returning None): no note, as today.
  - `_on_close` whose first H returns False calls it a second time.
- **Menu** (`_run_menu` with the fake SDK, as `test_fw3_round7_menu_silent.py` does; the fake's `send_command_joints_hold` returns False).
  - FLKL jogged, then SPACE, then K with frames fresh: `FLKL 0` goes out before the C WDOG query. The same with V before the version query.
  - Neutral live, then SPACE, then K: the whole zero frame goes out before the query.
  - FLKL jogged, then SPACE, then silence: one whole zero frame on the first silent pass.
  - The note is printed.
  - Keep: with the H returning None, K after SPACE sends no frame, as today.
- **Board model.** Round 7's `_Board` (`test_fw3_round7_jog_hold.py:190`) with the H write returning 0: drive 0 at the end, as `s7_short_h_realtime.py short` measures. It must pass 3 runs in a row.
- **Also run, not committed:** `s7_short_h.py` with `short0 held`, `raise0 held` and `short0 owed`, and `s7_short_h_realtime.py short`. Report each RESULT line.

**Mutation.** Each of these must be killed:
- `send_command_joints_hold` returning None again (today's code);
- `hold_all` ignoring a False return;
- `hold_all` treating any falsy return (None included) as failed;
- `hold_all` returning `bool(result)` (None becomes False);
- `hold_all` owing only the held joint on False, not the unpaid zeros (case (i) kills it);
- `_hold_all` taking the success branch on False (no note);
- `_on_close` not retrying on False;
- the menu's SPACE clearing `prev_jog` and `neutral_live` on False (today's code);
- the menu's SPACE printing no note on False.

Round 7's J9 ("hold_all not owing the held joint") must stay killed; re-express it on the new code.

**Keep.**
- A whole H owes nothing. A raising H still owes and propagates.
- `hold_count` moves only on a whole H, under `_write_lock` (round 7, item 5).
- Hold All is never refused.
- An owed zero after a short H that did reach the boards is harmless. It stops a joint already stopped, or aborts a run started since, which is the safe side (round 7's precedence).

### 2. A failed owed zero drops the other owed joints (S7-3 medium; same as D7-1 and M7-2)

**Problem.**
- In `_check_automatic_ends` (`jog_hold.py:207-215`), `self._owed.clear()` (`:210`) runs before the loop. When the first `_send` raises, the `finally` (`:214-215`) arms only that joint's repeat, and the exception leaves the loop. Every later joint is neither sent, owed nor pending.
- `hold_all` makes two owed joints when the H fails with a pending zero (the held joint plus the pending one).
- **Repros:**
  - `$B/r7_safety/s7_two_owed.py <checkout> two`: `[two failing write(s)] RESULT keep-alives after Hold All: 51  watchdog tripped: False  drive 5 s later: {'FLHL': 0, 'FLKL': -200}`. With `one` (only the H fails), both joints end at 0.
  - `$B/r7_default_path/probes/probe_owed_loop_raise.py`: `RESULT last value on the wire per joint: {'FLHL': 0, 'FLKL': -200} | owed: [] | pending: []`.
  - The mutation verifier, with owed `[FLKL, FRKL]` and the first zero raising: `owed after [] pending ['FLKL']`; FRKL never gets a zero.
- **Reach.** It needs two failed writes in a row and the two-joint timing, so it is a double fault, and the operator has seen "Press Hold All again". But when writes recover, the keep-alive keeps feeding the watchdog, so the dropped joint drives until the next Hold All. It breaks item 1's "deferred, never dropped", for the joint that was driving.

**Fix.**
- The owed-zero payment attempts every owed joint in the same call.
- Each joint's 150 ms repeat is armed in a `finally`, as S-4 does.
- The first exception is re-raised after the loop.
- No owed joint may be left neither sent, owed nor pending.

**Test** (each must fail at 4092fc0a).
- Two owed (FLHL, FLKL), and the first send raises:
  - the call raises that exception;
  - `FLKL 0` went out in the same call;
  - `pending_zero_joints == ['FLHL', 'FLKL']` and nothing is owed;
  - 150 ms later both zeros go out.
- Both sends raise, with distinct messages: the first one propagates, and both repeats go out 150 ms later.
- `$B/r7_safety/test_s7_findings.py::test_s7_3` as a committed test.
- **Also run, not committed:** `s7_two_owed.py` with `two` and `one`. Both must end at drive `{'FLHL': 0, 'FLKL': 0}`.

**Mutation.** Each of these must be killed:
- the loop stopping at the first raise (today's code);
- the repeat armed only when the send returned;
- the exception swallowed;
- the last exception re-raised instead of the first.

Round 7's item-1 mutants on this loop must stay killed; re-express them on the new loop: J2 (no zero on the first fresh call), J3 (no repeat after the owed zero) and O37 (owed not cleared after paying). J6 (owed re-sent every stale tick) is in the stale branch (`:198-206`) and must stay killed too. The ids are the mutation lens's; your round-7 DONE lists the same mutants by description.

### 3. A press in the same tick period as an H goes out on stale frames (S7-2 medium, a regression against 62e60739)

**Problem.**
- When one call sees both a moved `hold_count` and stale frames, `_check_automatic_ends` returns "hold" (`jog_hold.py:193-197`) before it looks at freshness (`:198`). `on_press` refuses only on "stale" (`:111-112`), so it sends `J<name> <pwm>`.
- `jog_gate` and `keepalive_gate` do not look at frame age (`calibration_logic.py:944-957`, `:751-783`), so nothing else stops it.
- 62e60739 had an unconditional `if not self._fresh(): return False` (base `jog_hold.py:94-95`).
- **Repro** (`$B/r7_safety/s7_press_after_h_stale.py <checkout> holdall`): `on_press returned True`, then `[holdall] RESULT wire from the H on, all while stale: [(1.2, b'H\n', 'ok'), (1.2, b'JFLKL -200\n', 'ok'), (1.25, b'JFLKL 0\n', 'ok')]`. `auto` gives the same after `~\nH\n`. At 62e60739 both give `on_press returned False` and the H only.
- The no-fault random check found it independently (`$B/r7_safety/fuzz2.py`, seed 1073: "nonzero J while stale").
- One PWM 200 line goes out on stale frames, against F10 and round 7's "a press while stale sends nothing". The next tick ends it. The window is narrow: an H since the last 50 ms tick, then a press before the next one, while stale.

**Fix.** `on_press` refuses whenever frames are stale, whatever `_check_automatic_ends` returned, before the press's own send (the check's one stale-end zero still goes). This restores the base's unconditional freshness check. Place it right after the `_check_automatic_ends()` call, which settles the H and the owed zeros, and before the missed-release `_stop` and the send.

**Test** (each must fail at 4092fc0a, except the keep).
- FLKL held, then stale, then `hold_count` moves, then `on_press('FRKL', 200)` before any tick: it returns False, nothing is sent, `active` is None and nothing is owed.
- The same with the H written by `sdk._automatic_hold` through the real SDK: the wire is the H only.
- `$B/r7_safety/test_s7_findings.py::test_s7_2` as a committed test.
- Keep: with fresh frames and a moved `hold_count`, a press goes out (a press after an H is a new intent).

**Mutation.** Each of these must be killed:
- refusing only on "stale" (today's code);
- the freshness check placed before `_check_automatic_ends()` (the press then no longer settles the H: `active` is still set right after it).

J4d and X19 (the lens's J10 and J11) must stay killed. X19's line (`jog_hold.py:111-112`) moves with this fix: re-express it.

### 4. An exception inside connect()'s wait leaves the automatic hold off for good (S7-4 medium, a regression)

**Problem.**
- `connect()` clears `_connect_ready` at `krabby_mcu.py:1214`. Only `:1231` (after the frame wait) and `_abandon_connect` (`:1265`) set it back.
- `except Exception: return False` (`:1240-1242`) leaves it False, and a BaseException (KeyboardInterrupt, SystemExit) propagates with it False. The reader keeps running and the port stays open, so that SDK never sends an automatic hold again.
- **Repro** (`$B/r7_safety/s7_ready_flag.py <checkout>`):
  - `[KeyboardInterrupt in the 5 s wait] connect -> raised KeyboardInterrupt; _connect_ready False; reader alive True; port open True; running True`;
  - `RESULT an unrequested START + MOVE afterwards drew [] (auto_hold_count 0, calibration_live True)`.
  - An Exception in the wait gives the same with `connect -> False`.
  - 62e60739: `drew [b'~\nH\n'] (auto_hold_count 1, calibration_live False)`.
- **Reach.** The menu and single_joint_t call `connect()` outside their try, so Ctrl-C ends the process; the GUI connects on a worker thread. It bites an interactive session, or a caller that catches the interrupt and keeps the object. The `__init__` comment "True otherwise" (`:1149-1151`) is false on these paths.

**Fix.**
- `connect()` restores `_connect_ready` to True on every exit after it clears it: a `try`/`finally` from the clear to the end, BaseException included.
- What `connect()` does with the port and the reader on an unexpected exception is unchanged this round.
- Correct the `__init__` comment.

**Test** (each must fail at 4092fc0a, except the `TestNoAutomaticHoldInsideConnect` keep).
- KeyboardInterrupt raised by the 5 s pause (the `_sleep` hook): `connect()` raises it, `_connect_ready` is True, and an unrequested START then MOVE draws `~\nH\n` (`auto_hold_count` 1).
- An Exception raised by the 5 s pause: `connect()` returns False, and the same.
- An Exception raised by a later 0.02 s pause in the frame wait: the same.
- Round 7's `TestNoAutomaticHoldInsideConnect` still passes (no H inside the wait).
- **Also run, not committed:** `s7_ready_flag.py`. Both cases must draw `[b'~\nH\n']`.

**Mutation.** Each of these must be killed:
- no `finally` (today's code);
- the flag restored only in `except Exception` (the KeyboardInterrupt case kills it).

### 5. Tests the review asked for (tests only, no behaviour change; M7-1, M7-3, M7-4 = T7-1, M7-5, M7-6, T7-2, T7-3 = spec S7-3 medium; T7-4, T7-5, spec S7-4 minor)

Each test must pass at 4092fc0a and fail on its named mutant. Re-express a mutant where round 8's code moves its text. Mutant ids are the mutation lens's (`$B/r7_mutation/`).

- **M7-1, the epoch counter inside the lock (mutant O3).**
  - O3 moves `if whole: self.hold_count += 1` out of `with self._get_write_lock():` (`krabby_mcu.py:1464-1467`). It survives every round-7 test, the 100-trial race included.
  - Test: replace `sdk._write_lock` with a wrapper whose `__exit__` releases the lock and then, once an H is on the wire, calls `send_command_jog('FLKL', -200, hold_epoch=0)`. Expect `[b"H\n"]` only. Probe: `$B/r7_verify_mutation/probes/test_probe_o3.py`.
- **M7-3, item 1's bookkeeping (mutants O6, N37, N38, O25).** Three rig cases (probes: the `test_m73*` cases in `$B/r7_verify_mutation/probes/test_probe_jog.py`):
  - (a) Release FLKL (pending zero), then `hold_all` whose `write_h` raises: `owed_zero_joints == ['FLKL']`. Kills O6 and N37 (`self._owed.update(unpaid)` removed, `jog_hold.py:156`).
  - (b) FRKL released (pending), FLKL ended on stale frames (owed), then a fresh tick: FRKL's second zero still goes out at its due time. Kills N38 (`_pending_zero.clear()` before paying owed zeros).
  - (c) With FLKL held, `hold_count` moves and frames go stale before one tick: nothing is sent and nothing is owed, and nothing follows when frames return. Kills O25 (`if changed and self._fresh():` at `:193`; the mutant sends `FLKL 0` and owes another). With nothing held the case passes on the mutant, so FLKL must be held.
- **M7-4 and T7-1, item 10 driven deterministically (mutants O10, O17, N18).** Probes: `$B/r7_verify_mutation/probes/test_probe_connect.py`, `$B/r7_verify_tests/probe_t71.py`.
  - A CAL line read after the 5 s pause but before the first frame draws nothing: script `[(5.3, MOVE), (6.0, FRAME every 0.05)]`, with the line due before the frame. Expect only connect's `H\n`, at 6.0 s or later, and `auto_hold_count` 0. Kills O10 (`_connect_ready = True` right after the pause, `:1218`).
  - A matching line less than `AUTO_HOLD_REARM_S` (1 s) after the line read during the wait draws the H at once. Script `[(5.3, MOVE), (6.0, FRAME every 0.05)]`, then a MOVE by about 6.2 s; assert that its write time minus 5.3 is under 1.0, as `test_probe_connect.py:27` does. Kills O17 (`_last_auto_hold_at = now` in the waiting branch, `:1412-1416`). The mutant's clock starts at the wait-time line, so a MOVE 0.8 s after ready (1.5 s after that line) passes on it: keep the gap under 1 s from the wait-time line.
  - N18 (the flag cleared after `thread.start()`, `:1214-1217`): make the reader's start deterministic. For example, patch a `Thread` subclass into `krabby_mcu.threading` whose `start()` returns only after `_on_cal_line` has returned for a matching first line (script `[(0.0, MOVE), (6.0, FRAME every 0.05)]`). Expect no write before connect's H. Wait on a test-side wrapper on `sdk._on_cal_line`, not on `cal_line_count`: the count rises before `_on_cal_line` runs (`krabby_mcu.py:1310-1312`), and a count-based wait killed N18 in 0 of 12 runs (the wrapper: 12 of 12).
  - **Rewrite `test_start_and_move_during_the_wait_with_frames_flowing`** (`test_fw3_round7_sdk.py:304`). Today the repeating FRAME listed first keeps being due, so START and MOVE were not read before `connect()` returned in 11 of 15 runs (119 of 255 in the verifier's probe). It must prove the lines were read during the wait, by asserting it before `connect()` returns: for example, `cal_line_count == 2` checked from a wrapper on `_sleep` or at the moment connect's H is written. Reorder the script if needed. It must then kill, every run, the gate removed (R1) and the gate applied only while no frame has been seen yet (`front_frame_monotonic is None`, the tests verifier's mutant).
- **M7-5, connect_while_ticking's failure paths (mutants O15a-e).** Probes: `$B/r7_verify_mutation/probes/test_probe_cwt.py`, `$B/r7_default_path/probes/probe_cwt.py`, `probe_serial_sdk_fail.py`.
  - With a fake connect and a counting tick, no zmq:
    - connect returns: its value comes back, and the tick ran on the calling thread;
    - connect raises: the same exception reaches the caller (O15a, `connect_while_ticking.py:63`);
    - connect never returns, with `CONNECT_FRAME_TIMEOUT_S` patched small and a tiny `margin_s`: `RuntimeError` within a bound (O15d, `:53-57`), and the worker thread is a daemon (O15e, `:47`). Release the fake connect afterwards so the thread ends.
  - `start_serial_sdk_session` with fake PTY and HAL classes, and a helper that raises: both `pty.close()` and `hal_mcu.close()` are called, and the exception propagates (O15b, O15c; `firmware_serial_loop.py:165-170`). `hal.server` imports zmq, so this test needs zmq: `importorskip("zmq")`, run here under the zmq stub.
- **M7-6, four smaller survivors.** Probe: `$B/r7_verify_mutation/probes/test_probe_m76.py`.
  - N15: `knee_guard_from_targets([('FLKL', 0.1), ('FRHL', 0.6), ('FRKL', -0.2)])` gives one note. The mutant turns the `continue` for a knee with no earlier hip target (`calibration_logic.py:358-359`) into `break`.
  - O34: Neutral live, then silence with V, K or 9 held: one whole zero frame on that pass. The mutant is `accepted_zero = only_if_needed` (`__main__.py:559`).
  - O26: C, START, our H, `CAL ROBOT BUSY` at +1.5 s, MOVE at +2.3 s: `~\nH\n` at the MOVE. The mutant lets BUSY reset `close_at` inside a closing window (`krabby_mcu.py:1403-1405`).
  - N11: C with no START, our H 3 s later, MOVE 0.5 s after that, with no line in between: `~\nH\n`. The mutant removes the already-over check in `_close_window_after_hold` (`:1501-1503`).
- **T7-2, a press as the first fresh call (the review's stash mutant).** Press FLKL, 0.1 s stale (zero owed), fresh, then `on_press('FRKL', 200)` as the first call. The wire begins `FLKL 0` (the stale end), `FLKL 0`, `FRKL 200`, and the next `FLKL 0` comes 150 ms after the second. FRKL re-sends in between, because the rig's `is_pressed` is True for every joint, so do not assert a literal list of four. The mutant makes `on_press` stash `_owed` before `_check_automatic_ends()` and put it back unless an H settled it; its wire is `['FLKL 0', 'FRKL 200', 'FLKL 0']`. Probe: `$B/r7_tests/probe_press_pays.py`.
- **T7-3 and spec S7-3, the GUI knee guard's states.** A fake-ttk behaviour test in `test_gui_calibration.py`:
  - FLHL at pos 0.9 with SENS state P: an FLKL uncurl jog through `_jog_joint` sends;
  - the same hip with state H: it is refused with the note.
  
  The mutant is `states=None` at `app.py:1216`; today only the source pin at `test_fw3_round6_hosts.py:213-215` kills it. Report it under item 5 in the DONE message, as round 7 item 2's GUI call-site mutant.
- **T7-5, three item-1 tests that pass at 62e60739.** `test_a_hold_all_while_a_zero_is_owed_settles_it` (`test_fw3_round7_jog_hold.py:80`), `test_end_for_hold_then_a_whole_h_drops_the_owed_zero` (`:91`) and `test_a_press_while_stale_sends_nothing_and_no_nonzero_after_the_fresh_zeros` (`:154`) first assert the stale zero (`['FLKL 0']`; `('FLKL', 0)` in the test at `:91`, which records tuples) and `owed_zero_joints == ['FLKL']`, before the H, `end_for_hold` or press step. Each then fails at 62e60739, as round 7's spec required.
- **Spec S7-4, the empty watchdog status.** Parametrize the held-key case (`test_fw3_round7_menu_silent.py:79`, built by `_mcu()` at `:16-19`) over `[_on()]` and `[]`.
- **T7-4 (minor), the fixed 20 ms wait.** The four item-7 tests that expect an automatic H (`test_fw3_round7_sdk.py:229`, `:241`, `:260`, `:272`) use `_feed_at`'s fixed `time.sleep(0.02)` (`test_fw3_round6_sdk.py:235-240`).
  - For an expected H, replace the fixed wait with a bounded wait, for example `_wait(lambda: _holds(sdk) == [...])`.
  - For the negatives in the same class (`:216`, `:251`, `:282`), count lines only after `_on_cal_line` returns, for example with a test-side wrapper on `sdk._on_cal_line` that counts returns.
  - Prefer a new helper. If you change `_feed_at` itself, every existing caller (43 call sites in four files: `test_fw3_round6_sdk.py`, `test_fw3_round6_hosts.py`, `test_fw3_round7_sdk.py`, `test_fw3_round7_item9.py`) must still pass.
  - Check, in a scratch copy: with `time.sleep(0.03)` as the first statement of `_automatic_hold`, the four still pass (today they fail), and W1 (the window dropped at a whole H) is still killed.

Not required: E5, O18, O36, N10 and N14. The lens judged them equivalent.

### 6. The automatic hold's retry comment and its "H sent" notice (S7-5 minor)

**Problem.**
- The reader sets `_last_auto_hold_at = now` before it calls `_automatic_hold` (`krabby_mcu.py:1414-1416`). So a raised or short automatic H is retried only after `AUTO_HOLD_REARM_S` (1.0 s, `:550`).
- Round 7's comment at `:1443-1444` says "the run's next line retries the H", which the code does not do.
- The notice `ERR HOST unrequested calibration, H sent (...)` (`UNREQUESTED_CAL_NOTICE`, `:551`) is recorded at `:1437`, before the write. A short write logs no "automatic H failed" line.
- **Repro** (`$B/r7_safety/s7_auto_retry.py <checkout> raise`, and `short`): after START, `writes [] ... notices ['ERR HOST unrequested calibration, H sent (...)']`; nothing for the MOVEs at +0.10 to +1.00 s; `MOVE at +1.05 s -> writes so far [b'~\nH\n']`.
- 62e60739 has the same timing, so the behaviour is not new. The comment and the notice are wrong.

**Fix.**
- The automatic hold keeps its 1 s re-arm, unchanged since round 6.
- Correct the comment at `:1443-1444`: the retry comes at the run's first matching line more than `AUTO_HOLD_REARM_S` after this one.
- Qualify `_write_hold`'s docstring (`:1455-1457`) the same way. "The run's next progress line draws the automatic hold, the lost H's retry" holds after a failed operator H; after a failed automatic H, the retry waits for `AUTO_HOLD_REARM_S`.
- The "H sent" notice is recorded only after `_write_hold` returned True.
- A raised or short automatic H records a notice saying it failed and will be retried after `AUTO_HOLD_REARM_S`, for example `ERR HOST unrequested calibration, H failed (retried after 1 s) (...)`. It keeps the `ERR HOST unrequested calibration` start. A short write is logged at error level, as a raise is.
- With the port closed (`:1438-1439`) no H was written: record the failed notice too.
- `auto_hold_count` still counts attempts, as today.
- `SETUP.md:377` names both notices. Pin the new one, and keep round 6's pin of the "H sent" notice (`test_fw3_round6_docs.py:115`, `:214`) true.

**Test** (each must fail at 4092fc0a, except the keep).
- An unrequested START whose automatic-H write raises: the failed notice and no "H sent" notice. A MOVE at +0.5 s: nothing. A MOVE at +1.05 s: `~\nH\n`, then the "H sent" notice.
- The same with a short write (count 0).
- Keep: a whole automatic H records only the "H sent" notice (`test_fw3_round6_sdk.py:253` still passes).
- **Also run, not committed:** `s7_auto_retry.py` with `raise` and `short`. Expect `~\nH\n` at +1.05 s, as today, and the new notice.

**Mutation.** Each of these must be killed:
- the "H sent" notice recorded before the write (today's code);
- the failed notice missing on a short write;
- the re-arm clock cleared on a failure (the MOVE at +0.5 s would draw an H).

### 7. Docs: the menu's one zero frame (spec S7-2 minor)

**Problem.**
- `front_frames_fresh`'s docstring (`krabby_mcu.py:1271-1277`) says "Two writes still go out: an operator's H, and the GUI's one `J<name> 0`". It leaves out the menu's one zero frame (round 7, item 6; `__main__.py:559-565`). SETUP's checklist item 13 (`SETUP.md:392`) does list it.
- `SETUP.md:376` still says "the menu sends no jog frame", although the next sentence gives the exception. `test_fw3_round7_docs.py:123` pins only the GUI half of the old sentence.

**Fix.**
- `front_frames_fresh`'s docstring lists the menu's one whole zero frame among the writes that still go out.
- `SETUP.md:376`'s clause becomes, for example, "the menu sends only its one zero frame (below)".
- Pin both: the new clause, the old clause gone, and the docstring naming the menu's zero frame.

**Mutation.** Remove each new pin's sentence in a copy: each must be killed.

## Gates

1. **Baselines.** Before the first edit, build native, then run gate 2's suites at 4092fc0a. They must match the table above.
2. **Native first.** Configure `tests/native/firmware` into `build/native-firmware-tests` with the FETCHCONTENT dirs and run `make -C firmware test-native`, as `$B/gates7.sh` does (masked with `$B/masked.sh`; the script's line 7 points `B` at the /tmp scratch, so set it to your copy). Result: **50/50**. Without the `krabby_host` sim library, about 143 unit and 28 integration sim tests skip. Then run the Python suites masked and offline:
   - `python -m pytest -q tests/unit/firmware --timeout=60 --timeout-method=thread`: 2076 plus the new tests passed, 2 skipped plus the zmq-gated `start_serial_sdk_session` test(s), 2 errors.
   - `pytest tests/unit/ -q --timeout=60 --timeout-method=thread`: failure set identical to 4092fc0a's (818 lines).
   - `tests/integration/firmware`: 28 passed, 108 skipped, the same 4 zmq errors.
3. **tk stub.** Run `test_gui_calibration.py` and `test_battery_telemetry.py` with the import-only tkinter stub (`$B/mutation/stub`) at 8593ccd0, 4092fc0a and HEAD. Report the three failure sets. HEAD's must still equal 8593ccd0's: the 12 `TestCalibrateDialog*` stub errors, 0 failed.
4. **zmq stub** (`$B/default_path/stub/zmq.py`), at HEAD:
   - `test_fw3_round7_serial_sdk.py`: it passes;
   - the new `start_serial_sdk_session` cleanup test: it passes, at 4092fc0a too (tests only).
5. **Reviewers' repros** against HEAD, not committed. Report each result line.
   - `$B/r7_safety/s7_short_h.py <checkout>` with `short0 held`, `raise0 held` and `short0 owed` (PYTHONPATH = the tkinter stub): drive `{'FLKL': 0}` in all three, and the "Hold (H) failed" note in the two short cases.
   - `s7_short_h_realtime.py . short`, run from the checkout under `masked.sh`: drive `{'FLKL': 0}`.
   - `s7_press_after_h_stale.py` with `holdall`, `auto` and `none`: `on_press returned False` in all three. The wire from the H on is the H only (`holdall`: `H\n`; `auto`: `~\nH\n`), and empty for `none`.
   - `s7_two_owed.py` with `two` and `one`: `{'FLHL': 0, 'FLKL': 0}`.
   - `s7_ready_flag.py`: `drew [b'~\nH\n']` after the KeyboardInterrupt and after the Exception.
   - `s7_auto_retry.py` with `raise` and `short`: `~\nH\n` at +1.05 s and nothing before; the notice says the H failed.
   - `cd <HEAD checkout> && python -m pytest -p no:cacheprovider -q $B/r7_safety/test_s7_findings.py`: all 3 pass.
   - Round 7's list, with the adapted copies in `$B/r7_default_path/repros/`:
     - `repro_stale_jog.py` 0.5, 1.0 and 1.6;
     - `e2e_jog_stale.py` 0, 0.5, 0.9 and 1.7 (lib at `build/native-firmware-tests/krabby_sim_host/libkrabby_host.so`);
     - `race_m8.py gilrelease 400`.
   - Copy each script's whole directory: the s7 scripts import `s7_app_rig.py` and `fuzz_jog.py` from their own directory.
6. **Byte-identical.**
   - `git diff --stat 4092fc0a HEAD -- firmware/arduino tests/native firmware/Makefile bench firmware/gui/stm_adapter.py hal/server/jetson/krabby_mcusdk.py` prints nothing.
   - The same for `'firmware/fixround-outputs/*.hex' firmware/fixround-outputs/hallcal-1130/MANIFEST.md firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_5.md firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_6.md`.
   - `git rev-parse 4092fc0a:firmware/arduino HEAD:firmware/arduino` gives 980bf9d5 twice; `tests/native` gives 0b6e1b15 twice.
   - `sha256sum` of the hallcal-1130 hexes matches MANIFEST.
7. **Mutation.** Run each item's mutants in a scratch copy, never committed, and report killed or survived per item.
   - Items 1 to 4, 6 and 7 name new mutants.
   - Item 5's are the reviewers' survivors, by id.
   - Round 7's mutants whose text round 8 moves are re-expressed and must stay killed: the owed loop's J2, J3 and O37 (item 2); `hold_all`'s J9 (item 1); `on_press`'s X19 = J11 (item 3); and `_on_close`'s second H, round 7's "close's second H removed" (item 1).
8. **Not run here:** the Tk wiring on real tk, the serial_sdk tests on real zmq, and the isaacsim-marked tests. Give the reason for each.

## Commit and report

- Commit as you go on `feat/hall-calibration-end-detection-fw3`. Don't merge, push or archive.
- Commit this file byte-identical as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_7.md`.
- Add DECISIONS.md §16, "Host review 7 (HOST_REVIEW_7.md, on 4092fc0a) and what round 8 did", with one row per item, as §15 does. Do not edit §15.
- No new hexes. MANIFEST.md is unchanged.
- When you finish, SendMessage the host (`local_2285e09e-626d-4483-9a70-ab471bcf8514`) `DONE fw3 round 8 <HEAD>`. Include:
  - per item: the tests, and the mutants killed or survived;
  - the gate numbers against the baselines;
  - the three tk-stub failure sets;
  - the zmq-stub runs;
  - the repro result lines;
  - the "not run here" list.
- Nothing touches hardware: no serial port, no flashing. No downloads or installs.

## Not this round

- **M7-7's three survivors.**
  - O20 (`frames_fresh` raising treated as fresh, `jog_hold.py:96-102`): it is round 6's code, byte for byte.
  - N24 (`send_command_jog` returning True on a closed port, `krabby_mcu.py:1955-1956`): no caller sees a difference. The GUI maps False to None, and JogHold treats None like a sent line.
  - O9 (no `_connect_ready = True` in `_abandon_connect`, `:1265`): no caller sees a difference. The reader is joined there, and the next `connect()` clears the flag again; after item 4's `finally` the line is redundant.
- **S-7 stays deferred:** no change to `decode_win32_keys` until the laptop has checked `msvcrt.kbhit()` after a prefix.
- **Everything under round 7's "Not this round" stays there:**
  - **H6.** The laptop keeps its own yaw jog PWM.
  - **Firmware findings.** These need firmware src: C2's HOME repeat, LL-1, LL-5, the BC-8 fixes 1-4, F7's limiter, F12's `wdt_` and F13's crawl rule.
  - **The runner's fw3 port (FW3C-*).** That is another job.
  - **The isaacsim-marked runs.** The host runs them later: `test_hal_fullsim_serial_sdk.py` and `test_krabby_mcu_sdk_jog_each_hal_joint_moves_only_its_isaac_dof`.
  - **Noted for a later round:** in the menu, a jog key pressed during the menu's own calibration while FRONT is silent logs "calibration aborted" and stops the watch, but sends nothing (`__main__.py:816-821`, then the silent return).
  - **Unchanged rules:** item 8's rule that a hip with no position does not block the guard, menu key 9's bare C at 128, and the refill decision. These are Nick's.
