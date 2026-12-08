# REQ fw3: host review of round 6, and round 7 (host tools and docs)

From the host, 2026-12-08. Drafted by opus·high, fact-checked against 62e60739 by fable·high ("send with corrections"); the host applied the corrections and settled the drafter's open questions.

**Base:** branch `feat/hall-calibration-end-detection-fw3` at **62e60739** (round 6, on 8593ccd0). The hexes were built from 4746dd19.

**Inputs:**
- **The review.** Workflow `wf_ba3d084f-fa9` ran five lenses on 62e60739: safety, spec, default path, mutation and tests. An independent verifier re-checked each finding. Where the two disagree on severity, this list uses the verifier's.
  - Finding ids below are the lenses' own. Two pairs clash, so they are written "spec S-1" and "spec S-2" (the spec lens), and "mutation D-1" (the doc-pin finding, not the Isaac one).
  - Repro and probe scripts are under `/tmp/claude-1000/s/164450040461/scratchpad/fw3v6/`: `safety/`, `default_path/`, `mutation/` (specs in `mutation/specs/`), `tests/`, `verify_*/`. /tmp is wiped at boot, so copy what you use.
- **The host's gates on 62e60739** (`gates6b.out`, masked, offline). They reproduce your DONE numbers exactly:

| Gate | 62e60739 | 8593ccd0 |
|---|---|---|
| `tests/unit/firmware` | 1913 passed, 2 skipped, 2 errors | 1665 / 2 / 2 |
| `tests/unit/` | 225 failed, 5567 passed, 141 skipped, 593 errors; failure set (818 lines) identical | 225 / 5319 / 141 / 593 |
| `tests/integration/firmware` | 28 passed, 107 skipped, 4 errors | 28 / 107 / 4 |
| `make -C firmware test-native` | 50/50 | 50/50 |

  - Byte-identity: `firmware/arduino` is tree 980bf9d5 and `tests/native` is 0b6e1b15 at both commits. The hexes match MANIFEST (75bd0585 Rev 3, 19ee3b39 Rev 2). HOST_REVIEW_5.md is byte-identical (md5 077e70a9a81f2a3ed802e9db30d6a455).
  - **A trap:** build native's `krabby_host` sim library before the Python suites. Without it, about 143 unit and 28 integration sim tests skip.

**Verdict: round 6 is not accepted.**

What holds:
- Items 1 (torn write), 2 (unrequested calibration), 3 (keep-alive gates, boot-safe connect) and 6 (scan codes, latched select) hold, in the probes and by code reading.
- The lock order is clean.
- Scope and byte-identity are clean, and nothing from "Not this round" was done.
- All 248 round-6 tests pass, 3 runs out of 3.

What fails:
- **Critical.** A GUI jog whose hold ends on stale frames can keep driving after its release. The host's own spec asked for that behaviour.
- **Three majors:**
  - `single_joint_t` checks the knee guard only before the first `T`.
  - The Isaac `serial_sdk` transport can no longer connect.
  - 99 tk-gated tests fail at HEAD. CI's firmware job installs python3-tk (`test-firmware.yml:36`, `:55`), so they would fail there too.
- Mediums and minors are listed below; most are test gaps.

## Scope

- **Host tools, tests and docs.** Expected files:
  - `firmware/krabby_mcu.py`, `firmware/__main__.py`;
  - `firmware/gui/app.py`, `firmware/gui/jog_hold.py`, `firmware/gui/calibration_logic.py`;
  - `firmware/scripts/single_joint_t.py`, `firmware/SETUP.md` and `firmware/fixround-outputs/hallcal-1130/DECISIONS.md`;
  - new this round: `hal/server/isaac/firmware_serial_loop.py` and `tests/integration/firmware/test_mcu_sdk_eighteen_joint_jog.py`.
- **Tests.** New tests go in `tests/unit/firmware/test_fw3_round7_*.py`, and the serial_sdk test in `tests/integration/firmware/test_fw3_round7_serial_sdk.py`. Existing tests that change are updated, not deleted. These are expected to change:
  - `test_gui_calibration.py`, `test_battery_telemetry.py`, `test_fw3_round6_jog_hold.py` and `test_fw3_round6_sdk.py`;
  - `test_fw3_round6_docs.py`: its pin "C.4 holds end" (`:126`) carries the wrong sentence, so rewrite it;
  - possibly `test_gui_sensor_state.py`.
- **Byte-identical to 62e60739:**
  - `firmware/arduino/` and `tests/native/`;
  - every `.hex` and `hallcal-1130/MANIFEST.md`;
  - `firmware/Makefile` and `bench/`;
  - `hallcal-1130/HOST_REVIEW_5.md`;
  - also `firmware/gui/stm_adapter.py` and `hal/server/jetson/krabby_mcusdk.py`.
- **No new hexes.**
- **Wire:** no new command. The only new bytes are still `~\n`.
- **No Isaac launch this round:** the desktop's disk is low. The host runs the isaacsim-marked serial_sdk tests later.
- **Stubs stay outside the repo and are never committed.** Tk and zmq are missing on this desktop. Throwaway import-only stubs, as the reviewers used, live outside the repo; list what they cover under "not run here".

## Fix

### 1. A GUI jog hold that ends without an H leaves its joint driving (S-1 and D-3 critical; S-4 medium)

**Problem.**
- **The silent end.** On stale frames, `JogHold._check_automatic_ends` (`firmware/gui/jog_hold.py:145-154`) ends the hold through `_end_all_silently` (`:156-160`).
  - That sends nothing, and it also drops any pending second zero (`:160`).
  - A later release, Leave or FocusOut finds no active hold and sends nothing (`_stop`, `:165-166`).
- **Why the joint keeps going.** The firmware keeps the last `J` (`manualDrive`, `actuator_manager.h:439-454`).
  - The keep-alive pauses at frame age 0.7 s (`krabby_mcu.py:524`, loop `:1632-1638`) and resumes on the first new frame.
  - So a frame gap of about 0.7 to 1.45 s during a held jog never trips the 750 ms watchdog. The joint drives at PWM 200 until Hold All.
- **Repro, board model.** `safety/repro_stale_jog.py 1.0` gives:
  - `J lines written after the release at 2.5 s: []`;
  - no trip;
  - `board drive at t=4.5: {FLKL: -200}`.
  
  Controls: a 0.5 s gap gives two zeros and drive 0; a 1.6 s gap trips the watchdog and gives drive 0.
- **Repro, real three-board firmware.** `verify_default_path/e2e_jog_stale.py` with a 0.9 s gap: PWM is still 200 four seconds after the release.
- **A regression.** Base always sent `J<name> 0` on release (8593ccd0 `app.py:378-380`).
- **This was the host's error, not yours.** HOST_REVIEW_5 item 4 said stale frames end the hold "with nothing sent", and item 3's test (e) pinned it. That spec was wrong. These places carry it:
  - `test_fw3_round6_jog_hold.py:185-211`;
  - the jog_hold docstring (`:11-13`);
  - `SETUP.md:376` and `:539`;
  - DECISIONS row 4 (`DECISIONS.md:612`).
- **S-4, a release whose write raises.** `_stop` clears `_active` (`:168`) and arms the repeat only if `_sent` returned (`:169-170`).
  - A `J<name> 0` whose write raises (`_write_locked` re-raises, `krabby_mcu.py:1871-1872`) arms no repeat.
  - `safety/probes.py` P2: the sends are `[(FLKL,-200),(FLKL,0)]`, and no repeat follows.

**Fix (in `JogHold`).**
- **What counts as owed.** A hold that ends without a `J<name> 0` and without an H written by this process leaves a zero owed for its joint.
  - Today that is the stale-frame end.
  - It also covers Hold All when the H write raises. Put this in `JogHold` so it is tested tk-free, for example `JogHold.hold_all(write_h)`. It ends every hold and calls `write_h()`. If that raises, it marks the joint that was held, and any pending zero, as owed, and re-raises. `_hold_all` calls it; pin that call in `APP_SRC`.
  - `_on_close` is not covered: `_connected` is already False there (`app.py:1455`), and `close()` and `destroy()` follow, so nothing could pay. Instead, on close, if the H raises, try `send_command_joints_hold()` once more (the SDK prefixes `~\n` after its 150 ms pause). `close()` then stops the keep-alive, and the boards' watchdogs stop the joint.
- **Precedence.**
  - When one call sees both a moved `hold_count` and stale frames, the H wins: nothing is sent and nothing is owed.
  - An owed zero still goes out on the first fresh call even if this window sent a C or T meanwhile. It aborts that run or clears that joint's target, which is the safe side.
- **Pay it twice.**
  - Send `J<name> 0` once at the moment the hold ends. This is the one write allowed while frames are stale: the keep-alive wrote within its last period, so a reset FRONT's bootloader wait grows by well under a second.
  - Send it again, with the normal 150 ms repeat, on the first call (a tick or `on_press`) that sees fresh frames, before anything else is sent.
  - No other write goes out while stale.
- **A pending second zero** (from a release just before the frames went stale) is deferred while stale, never dropped. It is sent on the first fresh tick at or after its due time.
- **A release while a zero is owed** sends nothing extra while stale; the owed zero covers it.
- **An H written by this process** (`hold_count` moved) still settles every owed and pending zero, as today. `end_for_hold()` followed by a successful H also drops them. The H stops every joint, and a later `J` would abort a run started since.
- **S-4.** `_stop` arms `_pending_zero[joint]` in a `finally`, so a `J<name> 0` whose write raised is repeated 150 ms later, with the SDK's resync prefix. The exception still propagates.
- **Docs.**
  - Correct the jog_hold docstring, `SETUP.md:376` and `:539`, and DECISIONS §15. Say plainly that round 6's "nothing sent" was the host's spec error.
  - Also correct `front_frames_fresh`'s docstring (`krabby_mcu.py:1241-1244`).
  - In SETUP's checklist item 13 (`:392`), keep the pinned sentence and add its two exceptions after it: the GUI's one `J<name> 0` when a hold ends on stale frames, and the menu's one zero frame (item 6).

**Test** (`test_fw3_round7_jog_hold.py`; each must fail at 62e60739).
- **Rig level, on the Rig in `test_fw3_round6_jog_hold.py:19-58`.**
  - Press, hold 0.25 s, then stale:
    - exactly one `FLKL 0` at the stale tick;
    - nothing more during 1 s stale;
    - at the first fresh tick a `FLKL 0`, and another 150 ms later;
    - a release after that sends nothing.
  - A release while stale (zero owed): nothing extra while stale.
  - A release, then stale at +50 ms: the second zero is not sent while stale. It goes on the first fresh tick.
  - Hold All while a zero is owed (`hold_count` moves): nothing follows.
  - Hold All through `JogHold.hold_all` whose `write_h` raises: the exception propagates, and `J<name> 0` goes out on the next fresh tick.
  - S-4: a release whose send raises once; a tick 150 ms later sends `J<name> 0`.
- **Board model.** Use the real SDK, reader and keep-alive with `JogHold` wired as `app.py:805-810` wires it, as `repro_stale_jog.py` does. The port is a board model: `J` latch, H stops all, 750 ms host-silence watchdog fed by `J`, `C KA` and H.
  - Press, 1.0 s stale, fresh, release: a `J<name> 0` is on the wire after the gap, and the drive is 0 at the end.
  - Controls at 0.5 s and 1.6 s: drive 0 at the end.
  - It may run in real time (about 5 s); it must pass 3 runs in a row.
- **Rewrite, do not delete**, `test_stale_frames_end_the_hold_and_returning_frames_do_not_resume_it` and `test_stale_frames_send_no_delayed_zero_and_no_press_goes_out` (`test_fw3_round6_jog_hold.py:185-211`) to the new rule.
- **Doc pins** for the corrected SETUP sentence.
- **Also run, not committed:** `e2e_jog_stale.py` at 0, 0.5, 0.9 and 1.7 s, and report its result lines.

**Mutation.** Each of these must be killed:
- no zero at the stale end;
- no zero on the first fresh tick;
- no 150 ms repeat after the fresh zero;
- the pending zero dropped while stale (today's `clear()`);
- the pending zero sent while stale;
- the owed zero re-sent on every stale tick;
- the `finally` removed (S-4);
- `end_for_hold` keeping owed zeros after a successful H;
- `hold_all` not marking the joint owed when `write_h` raises.

These must stay killed by the rewritten tests: J4d (stale frames pause the hold instead of ending it) and X19 (a press accepted while frames are stale). After the fresh zeros, no nonzero `J` goes out until a new press, and a press while stale sends nothing.

**Keep.**
- A stop event with no hold and nothing owed sends nothing.
- No nonzero `J` before a new press.
- `RESEND_PERIOD_S` 0.1 and `REPEAT_ZERO_DELAY_S` 0.15.

### 2. single_joint_t's knee guard runs once; pot hips are judged as hall hips (S-2 and spec S-1 major; M-3 medium)

**Problem.**
- **The guard runs once.** `refused` is computed from `mcu.joints` before the loop (`firmware/scripts/single_joint_t.py:301-306`). The target loop (`:315-319`) checks only ERR lines.
  - With FLHL at 0.30, `[FLHL=0.6, FLKL=0.5]` sends `T FLHL 0.600` (641 edges) and then `T FLKL 0.500`, exit 0 (`safety/repro_knee_guard_sequence.py`).
  - With `FLHL=0.70` the hip is at 748 edges (`spec/repro/test_spec_repro_knee_after_hip.py`).
  - The firmware does not catch it: X1 allows a hip `T` up to 760 edges, and HOST-1 needs a failed C.
- **M-3, pot hips.** `knee_guard_note` / `knee_guard_from_joints` (`firmware/gui/calibration_logic.py:300-325`) take no SENS states.
  - So a pot hip (state P) at pos 0.9 refuses its knee ("FLHL reads 962 counts").
  - `hip_report` (`:258-270`) and `decide_neutral` skip that hip.
  - None of the three call sites passes states: `app.py:1208`, `__main__.py:592`, `single_joint_t.py:302`.

**Fix.**
- **A re-check before each target.** `single_joint_t` keeps its up-front check and also runs the guard on the live `mcu.joints` just before each target's `T`. On a refusal it prints the note and stops with "no further target is sent". The `finally` H still goes.
- **A list check up front.** Before any `T`, refuse a knee target when the last hip target of the same leg before it in the list is above 0.524. Compare in edges as the guard does: `round(v × 1069) > 560`, so 0.524 passes and 0.525 does not. Nothing is sent, and the run returns 1. `[FLHL=0.6, FLHL=0.1, FLKL=0.5]` is not refused by the list check; the in-loop check then judges the live hip.
- **M-3.**
  - `knee_guard_from_joints(joint, joints, pwm=None, states=None)` skips a hip whose SENS state is `P`, as `hip_report` does.
  - Pass the states at all three call sites: the GUI's `_sensor_states()` (`app.py:1167`), the menu's `_sensor_states(mcu)` (`__main__.py:300`), and `getattr(mcu, "sensor_states", ...)` in single_joint_t (`krabby_mcu.py:1734`).
  - The up-front list check skips a pot hip too.
- **Docs.** Update the single_joint_t docstring (`:27-29`) and DECISIONS §15.

**Test.**
- `[FLHL=0.6, FLKL=0.5]` with FLHL at 0.30: no `T` at all, rc 1, H sent.
- The hip moves past 560 during an earlier target that the list check cannot see. For example, the double sets FLHL to 0.6 when `T FRHL` is sent, with targets `[FRHL=0.1, FLKL=0.5]`. Expect `T FRHL` only, then the stop line, then H.
- `[FLHL=0.4, FLKL=0.5]` with FLHL at 0.30 sends both.
- `[FLHL=0.6, FLHL=0.1, FLKL=0.5]` sends all three targets when the double moves the hip to each `T`.
- A pot FLHL (state P) at 0.9 allows an FLKL uncurl jog, a knee `T` and a menu frame. The same hip with state H refuses all three.

**Mutation.** Each of these must be killed:
- the in-loop re-check removed;
- the list check removed;
- the list check using any earlier hip target instead of the last one;
- the P skip removed;
- the states not passed at each of the three call sites. For `app.py:1208`, an `APP_SRC` pin kills it here, and a test under the tk stub kills it on the laptop;
- Y13 (`specs/Y13_sjt_guard_first_target_only.json`): it is killed today and must stay killed.

### 3. The Isaac fullsim serial_sdk transport cannot connect (D-1 major)

**Problem.**
- `connect()` now waits for a FRONT frame received after its 5 s pause (`krabby_mcu.py:1191-1206`). That sim emits telemetry only when the caller ticks it.
- `start_serial_sdk_session` builds `HalKrabbyMCUSDK(..., auto_connect=True)` (`hal/server/isaac/firmware_serial_loop.py:156-160`) before its tick loop (`:161-171`), so nothing ticks during `connect()`.
- `_joint_deltas_after_sdk_jog` (`tests/integration/firmware/test_mcu_sdk_eighteen_joint_jog.py:143-147`) has the same shape.
- `default_path/repro_serial_sdk_real.py` runs on the real `libkrabby_host` three-board firmware:
  - 8593ccd0: "session up after 0.1 s (ticks 1)";
  - 62e60739: "RuntimeError: Failed to connect to MCU after 18.0 s (ticks 0)".
- What breaks: `IsaacSimHalServer(firmware_transport="serial_sdk")`, both tests in `test_hal_fullsim_serial_sdk.py`, and `test_krabby_mcu_sdk_jog_each_hal_joint_moves_only_its_isaac_dof`.
- **This was the host's miss.** HOST_REVIEW_5 item 3's consumer survey did not list this caller.

**Fix.**
- **The caller ticks, on its own thread.** `start_serial_sdk_session` builds `HalKrabbyMCUSDK` with `auto_connect=False`.
  - Only `connect()` runs on a worker thread (a daemon). `core.tick_firmware_without_physics()` reads the Isaac articulation (`firmware/sim/three_board_coordinator.py:107-116`), so it stays on the calling thread, called (with its 2 ms sleep) until the worker returns.
  - The worker's exception is kept and re-raised by the caller. A `RuntimeError` from `connect()` (`krabby_mcusdk.py:87-93`) reaches the caller.
  - Bound the loop at `CONNECT_FRAME_TIMEOUT_S` (18 s) plus a margin.
  - On a failed or timed-out connect, close the PTY and `hal_mcu` before raising, as the telemetry-timeout branch does.
  - The existing telemetry wait (`connect_timeout_s`) follows as today.
- **The same for `_joint_deltas_after_sdk_jog`.** A shared helper is your choice. If you make one, it lives in a module that imports without zmq (for example `firmware/sim/`), or `_joint_deltas_after_sdk_jog` imports it inside the function. `test_mcu_sdk_eighteen_joint_jog.py` must still collect without zmq: it is 18 of gate 2's 28 integration passes.
- **`connect()`'s frame wait stays as round 6 made it.**

**Test.** Add `tests/integration/firmware/test_fw3_round7_serial_sdk.py`, not isaacsim-marked.
- It drives `start_serial_sdk_session` against the real `libkrabby_host` three-board firmware without Isaac, as `repro_serial_sdk_real.py` does:
  - reset = boot + three-board loop + `firmware_setup`;
  - tick = `advance_millis(10)` + `firmware_loop_once`;
  - the 5 s sleep shortened as `_fast_connect_sleep` does.
- It asserts a session within a few seconds and a FLHY/RLHY/RRHY joint in telemetry, then closes the session.
- It must fail at 62e60739, by `RuntimeError` after 18 s, and pass after.
- It skips when the host library is not built (`HostLibraryNotBuiltError`) or zmq is missing: `hal.server` imports zmq, and no environment on this desktop has it.
- Run it locally with a throwaway zmq stub kept outside the repo (like `default_path/stub/zmq.py`), at 62e60739 and at HEAD. List it under "not run here (real zmq)": the laptop has zmq.

**Mutation.** `connect()` called before ticking starts (today's shape) must be killed. Run it under the zmq stub (without zmq the test skips).

### 4. 99 existing tk-gated tests fail at HEAD (T-1 major)

**Problem.** The masked gate cannot see these files: `test_gui_calibration.py` is skipped by `importorskip("tkinter")`, and `test_battery_telemetry.py` errors at collection. With an import-only tkinter stub they give:
- 8593ccd0: 244 passed, 12 errors (stub artefacts in the CalibrateDialog tests);
- 62e60739: 99 failed, 145 passed, 12 errors (`verify_tests/tk_wt_*.log`).

The 98 failures in `test_gui_calibration.py`:
- **37, from `_row`.** It passes a lambda to `JointRow` (`:98-101`), which now takes a `JogHold` (`app.py:337`, `:381-386`), so they fail with "'function' object has no attribute 'on_press'".
- **17, from `_gui()`.** It builds `KrabbyTestGUI` with `__new__` and no `_jog_hold` (`:633-638`), so `_hold_all` fails at `app.py:1219`.
- **44, from `run_live`.** `run_live(False, Mock())` is True, since `getattr(mcu, "calibration_live", False)` on a Mock is truthy (`calibration_logic.py:877`), so Calibrate and Neutral are refused.
- After a fixture fix, three pins still encode the pre-item-8 rule (Neutral refused whole when a hall hip reads past 560): `test_unarmed_neutral_ignores_hip_positions` (`:1042`), `test_a_satisfied_check_disarms_it` (`:1095`) and `test_done_does_not_arm_it` (`:1134`).

The 1 failure in `test_battery_telemetry.py`:
- `test_a_cached_battery_sample_does_not_survive_a_reconnect` (`:231-246`) patches `time.sleep` and `Thread`. So `connect()` spins to its 18 s deadline and returns False.

**Fix.**
- `_row` passes a `JogHold`, or a fake with `on_press` and `on_release`, and drives press and release through it.
- `_gui()` and every other `__new__` builder set `gui._jog_hold` (a `JogHold`, or a fake with `end_for_hold` and `hold_all`) and `gui._mcu.calibration_live = False`.
- `run_live` is unchanged. An unknown truthy `calibration_live` keeps refusing Calibrate and Neutral (fail closed); the fixture fix alone removes the 44 failures.
- Rewrite the three unarmed-Neutral pins for item 8, as you did in `test_gui_calibration_logic.py` (`TestDecideNeutral`, `TestNeutralGateU03`):
  - no position is allowed;
  - a hall hip past 560 is refused, armed or not.
- Move the battery test to `BootingPort` and `use_fake_boot_clock` (`fw3_sdk_fakes.py`), as `test_imu_telemetry.py:510-531` does.
- Optional: `test_gui_sensor_state.py:225` also passes a lambda to `JointRow`. It passes today because it never presses; give it a `JogHold` too.

**Test.**
- Run `test_gui_calibration.py` and `test_battery_telemetry.py` with an import-only tkinter stub kept outside the repo (copy `mutation/stub` or `tests/tkstub`) at 8593ccd0, 62e60739 and HEAD.
- HEAD's failure set must equal 8593ccd0's: the 12 stub errors only, 0 failed.
- The laptop's tk 8.6 run is the real gate.

**Mutation.** None of its own: this item restores tests. Their round-6 kills are listed in item 9.

### 5. A jog re-send can land after an H (S-5 and M-8 medium)

**Problem.**
- `JogHold.tick` reads `hold_count` (`jog_hold.py:121`, `:148`) and then sends (`:128-130`), with no lock shared with the reader's `_automatic_hold`.
- That hold raises `hold_count` before its write (`krabby_mcu.py:1379-1397`), and swallows a failed write (`:1389-1392`).
- **The race.** `safety/probes.py` P4 gives the wire order `JFLKL -200`, `~\nH\n`, `JFLKL -200`, then a silent end, and the release sends nothing.
  - On real threads (`verify_mutation/race_m8.py gilrelease`), 86 of 400 trials gave a nonzero `J` after the H with no `J 0` after it.
  - With no GIL release between check and write: 0 of 400.
- **A failed automatic H** still moves `hold_count`, so the GUI ends its hold although no H reached the boards.

**Fix.** The SDK is the arbiter.
- **The epoch.** It is bumped under `_write_lock` when an H is written. It may be `hold_count` itself.
  - `hold_count` rises only after the H write returned whole, inside the same lock hold.
  - A failed H write (automatic or operator) does not move it, and nor does a short one (no exception). The GUI's hold then stays active, so its release still sends `J<name> 0`. The live state still ends at the H call, as today.
  - Only the counter moves under `_write_lock`. `_end_run_state` takes `_cal_lock`, so it stays outside `_write_lock`: nothing is taken under `_write_lock` today, and that stays so.
- **`send_command_jog(joint, pwm, hold_epoch=None)`.** With an epoch given and `pwm != 0`, it drops the line when the epoch is older than the SDK's current one. The check and the write happen under the same `_write_lock`.
  - It returns whether it wrote.
  - `hold_epoch=None` keeps today's behaviour for every other caller.
- **JogHold passes the epoch it saw** (the value `_check_automatic_ends` read when the hold started) with every nonzero send of that hold. It never re-reads it at send time.
- **A dropped `J` is not a gate refusal.** No `J<name> 0` follows it; the next tick sees the moved `hold_count` and ends the hold, and the H has stopped the joint.
- **STM path.** The GUI passes the epoch only to an SDK that has `hold_count`. `stm_adapter.py` stays unchanged.

**Test.**
- **Deterministic, at three injection points:**
  - (a) The hold lands between `JogHold`'s check and the SDK call, as in P4: no `JFLKL -200` follows `~\nH\n`. This kills "the epoch check removed".
  - (b) The hold lands after `send_command_jog` was entered and before it owns `_write_lock`. Wrap the lock so the J's first acquire runs `sdk._automatic_hold(START)` first: the J is dropped. This kills "the check made before taking the lock".
  - (c) The hold lands right after the tick's `hold_count` read. Use a `hold_count` callable that returns the old value, then fires the hold: the J is dropped. This kills "`JogHold` re-reading the epoch at each send".
- **Wiring.** Add an `APP_SRC` pin for `_jog_joint` passing `hold_epoch` to `send_command_jog`. The round-7 tests and gate 5's scripts must wire `send` as app.py now does. Adapt the reviewers' scripts where the callback's signature changed, and say what you changed.
- **Real threads.** Use `race_m8.py`'s gilrelease interleaving, adapted, for at least 100 trials (it should take under about 20 s): 0 nonzero `J` after an H.
- **Injected failing H write.** The automatic hold's write raises:
  - `hold_count` is unchanged;
  - the GUI's hold stays active;
  - the next `J` carries the `~\n` prefix.
  
  Also the operator's `send_command_joints_hold()` raising: `hold_count` unchanged, the exception propagates.

**Mutation.** Each of these must be killed:
- the epoch check removed;
- the check made before taking the lock;
- `hold_count` bumped before the write;
- `hold_count` bumped on a short H write;
- `JogHold` re-reading the epoch at each send;
- the GUI not passing the epoch.

### 6. The menu goes silent with a joint still driven (S-6 medium)

**Problem.**
- While `front_silent(mcu)`, `send_jog_frame` returns before building any frame (`firmware/__main__.py:546-553`). So the last frame stays in force: a key released, or Neutral's 12 `T` targets.
- `safety/test_probe_menu_silent.py`: the last frame on the wire still carries FLKL 255, with watchdog "on" and with an empty status.
- With no watchdog records (which `jog_gate` allows), nothing stops it until frames return.
- The comment at `:547-549` ("a joint it cannot hear is not driven either") is wrong when the stall is on the host's receive side. The same claim is at `SETUP.md:376` ("the menu sends no jog frame").

**Fix.**
- **When a zero frame goes.** While `front_silent`, `send_jog_frame` sends one whole zero frame (all 18 joints, `send_commands_jog`) in two cases:
  - `prev_jog` has a nonzero entry;
  - `neutral_live` is set and the call is not the accepted-0 branch's (`only_if_needed` without `stop_neutral`).
- **After it.** It then sets `prev_jog` to zeros, clears `neutral_live` and returns. Otherwise it sends nothing while silent.
- **The trigger is that state, not the first silent pass.** A Neutral sent or re-sent during silence sets `neutral_live` again, and its targets must stop on the first pass after 0 is released.
- **The accepted-0 call never sends a zero frame for `neutral_live` alone** (round 3, A1: a zero frame before each T would restart the stall window and pulse a blocked joint with no ERR STALL).
- **On the frozen firmware a whole zero B frame clears Neutral's targets.** Each pair runs `manualDrive(0)`, which sets `hasTarget` false (`actuator_manager.h:439-441`, `arduino.ino:735-752`).
- Normal frames resume when frames return.
- Fix the comment and SETUP's sentence.

**Test** (`_run_menu` with `_SilentGateMcu`).
- q held, then silence: exactly one frame, all zeros, on the silence pass, and none after while silent (watchdog on and empty).
- Neutral live, then silence: one zero frame.
- Idle, then silence: no frame.
- 0 held through the silence onset and three more passes: the T lines continue, with no zero frame between them. Then 0 released while still silent: exactly one zero frame, then none.
- Frames back with q held: a frame with FLKL 255.

**Mutation.** Each of these must be killed:
- no zero frame (today's code);
- a zero frame on every silent pass;
- a zero frame when nothing was driven;
- the zero frame only on the first silent pass;
- a zero frame from the accepted-0 call for `neutral_live` alone.

### 7. This process's own H makes its run's in-flight lines "unrequested" (S-3 and D-2 medium)

**Problem.**
- `send_command_joints_hold` calls `_note_hold` → `_end_run_state` (`krabby_mcu.py:1983-1990`, `:1394-1407`), which drops the requested window before the H is written, with no grace.
- A line of the same run that is still in flight then matches `UNREQUESTED_CAL_RE` (`:1366-1370`). It draws `~\nH\n` and a red "ERR HOST unrequested calibration" notice, and moves `hold_count`.
  - `safety/probes.py` P1: writes `[C 150, H, ~\nH\n]`, `auto_hold_count` 1.
  - `default_path/repro_hold_race.py` gives the same, also with the H 0 ms after the C.
- **This was the host's rule gap.** HOST_REVIEW_5 item 2's "Ways out" said an H ends the window.

**Fix.**
- **The live state.** An H written by this process (Hold All, SPACE, ESC; `send_command_joints_hold`) ends the live state at once, as today.
- **A whole H.** When the H's write returned whole and a requested window is open, the window becomes a CLOSING one: `started` False, `close_at` = now + `CAL_REQUEST_GRACE_S` (2 s).
  - A `CAL ROBOT START` read inside a closing window does not re-open it. (Today START clears `close_at` on any open window, `krabby_mcu.py:1349-1352`.) So a run that survived our H, or another tool's run starting inside the 2 s, gets the automatic hold at its first matching line after the 2 s.
  - Mark "closing" with its own flag. It is not the same as the window a C opens, which waits for its START: a START inside the C's own window opens it until its end line, as today.
  - The window after an end line (DONE, FAIL or ABORTED) is a closing one too. A START 1 s after our own DONE with no new C is another run.
- **A failed H.** When the H's write raises or comes back short, the window is dropped at once, as today. The run's next progress line then draws `~\nH\n`, which is the lost H's retry.
- **Unchanged.** `connect()` and `close()` still drop the window at once. A new `send_command_calibrate` opens a fresh window.
- Update `SETUP.md:377` and the `_note_hold` docstring.

**Test.**
- C 150, START, MOVE, Hold All, then `CAL LEFT END RLKL curl switch` at +0.5 s:
  - writes `[b"C 150\n", b"H\n"]`;
  - `auto_hold_count` 0 and no notice;
  - `calibration_live` False right after the H.
- C, START, MOVE, Hold All, a MOVE at +0.5 s: nothing. The same run's MOVE at +2.1 s: `~\nH\n`.
- C, Hold All at +0 ms, START at +0.3 s, MOVE at +2.5 s: `~\nH\n` at the MOVE.
- C, Hold All at +0 ms, then START, then `CAL ROBOT ABORTED H`: no automatic hold.
- C, START, Hold All whose write raises, MOVE at +0.5 s: `~\nH\n`, and the exception propagated.
- C, START, DONE, then a START 1 s later with no C, MOVE at +2.5 s: `~\nH\n` at the MOVE.

**Mutation.** Each of these must be killed:
- the window dropped at a whole H (today's code);
- the live state not ended at the H;
- START re-opening a closing window;
- the window kept after a failed H write;
- the C's own window treated as closing (its START would no longer open it).

### 8. decode_win32_keys blocks on a lone prefix character (S-7 medium): DEFERRED, no code change this round

**Problem.**
- After `'\xe0'` or `'\x00'`, `decode_win32_keys` calls `getwch()` unconditionally (`firmware/__main__.py:91-104`, `:101`).
- A typed `à` (AZERTY 0, Italian layouts, Alt+0224) is a lone `'\xe0'`. The loop then blocks until the next key and drops it, which may be SPACE or ESC (`safety/probes.py` P3). While it blocks, no heartbeat goes out, so fw3 boards stop on their own.

**Why it is deferred.**
- A `kbhit()`-gated consume is safe only if `msvcrt.kbhit()` is true right after `getwch()` returned the prefix of a real two-part key. The host cannot check that: the UCRT may keep `_getwch`'s second half in a push-back buffer that `_kbhit` does not see.
- If `kbhit()` is false there, the scan code would be read as a key on the next press. Up, Del and F10 are retract keys, so that is round 6's H3 again, on the common path, at PWM 255.
- HEAD's unconditional second `getwch()` (round 6 item 6) stays this round. Do not change `decode_win32_keys`.
- The host asks the laptop to check the Windows behaviour first, and the fix is specified after that.

### 9. Tests the mutation and test lenses asked for (tests only, no behaviour change; M-1, M-2, M-4..M-7, T-2, T-3 medium; mutation D-1 minor)

Each test must pass at 62e60739 and fail on its mutant. Re-express a mutant where the round-7 code moves its text.

- **M-1, a long own run.** C at 1000.0, START at +0.5, MOVE at +10, END at +100: writes `[b"C\n"]` only (`mutation/probe_longrun.py`). The existing test `test_the_sdks_own_run_gets_nothing` (`test_fw3_round6_sdk.py:262-267`) feeds everything inside 2 s. Mutant: X18.
- **M-4, result lines with no window.** Parametrize `test_result_lines_never_trigger` (`:269-282`) over every robot-level and follower result, error and busy line, with no window open:
  - `CAL ROBOT DONE ...`, `ABORTED H`, `FAIL ...`, `ERROR usage`, `BUSY`;
  - `CAL LEFT ERROR ...`, `CAL LEFT BUSY`, follower FAIL and ABORTED.
  
  Mutants: Y1-Y6, M4.
- **M-5, the window and the live state.**
  - A late `CAL LEFT END` or `CAL LEFT PARK` 1 s after an own DONE gets nothing (M20).
  - An ERROR, then separately a BUSY, at +1.9 s and START at +3.0 s get nothing (X3, X4).
  - `connect()` ends a live run left from before (M21).
  - A lone `UNKWN` frame makes `front_frames_fresh()` True (X16).
  - `running` False with a live thread reads stale (Y15).
  
  Probes: `mutation/probe2.py`.
- **M-6, the frame-age boundary.** A 0.5 s old frame keeps `C KA` going; at 0.71 s it pauses. Mutant: Y19.
- **M-7, the guard note and QuickEdit.**
  - The knee note names its own hip for RRKL, MLKL and FRKL (X32; the line is `calibration_logic.py:312`).
  - `_FakeKernel32` starts with 0x80 clear (`test_fw3_round6_sdk.py:597-598`) and ends with 0x80 set (Y14).
- **T-2, a real wall-clock step.** `test_a_wall_clock_step_back_cannot_make_old_frames_fresh` (`:444-449`) runs on the fake clock, so it cannot see the clock source. Rewrite it:
  - leave `_clock` unset, so the real `_now()` runs;
  - let the reader stamp a frame and assert the stamp is within 1 s of `time.monotonic()`;
  - step `time.time` back 3600 s: still fresh;
  - move `krabby_mcu._real_monotonic` forward past 0.7 s: stale.
  
  Mutant: `_real_monotonic = time.time` (`krabby_mcu.py:37`; tests lens "mutant B").
- **T-3 and M-2, the Tk wiring.** Use headless fake-ttk tests in `test_gui_calibration.py` where the harness allows (it records `bindings`, `:56-62`), plus source pins that run here in the style of `test_fw3_round6_hosts.py`'s `APP_SRC`. Cover:
  - `<ButtonPress-1>`, `<ButtonRelease-1>` and `<Leave>` wired to `on_press`, `on_release` and `on_leave` (`app.py:381-386`);
  - `self.bind("<FocusOut>", ...)` (`:815`) and its `event.widget is self` filter (`:829-831`);
  - `self.after(JOG_TICK_MS, self._jog_tick)` in `__init__` and in `_jog_tick`'s `finally` (`:818`, `:833-837`);
  - the `JogHold(...)` arguments `is_pressed`, `hold_count` and `frames_fresh` (`:805-810`);
  - `end_for_hold()` before the H in `_hold_all` (`:1219`) and in `_on_close` (`:1456`). After item 1, `_hold_all` calls `JogHold.hold_all`; pin that instead, and pin `_on_close`'s second H attempt.
  
  Mutants: A1-A8, J4b2, J4c2 (`mutation/specs/A*.json`, `J4b2_*`, `J4c2_*`), and the tests lens's three-line deletion. Re-express J4c2 and A5 on item 1's new call sites.
- **Mutation D-1, doc pins.** Pin these, in `test_fw3_round7_docs.py` or the round-6 docs file:
  - step 5a's "keep the host silent for 2 s" (`SETUP.md:528`);
  - "`CAL_RESULT_REPEAT_MS` (1000 ms)" (`:348`);
  - "once, about 1 s later" (`:346`).
  
  Mutants: D4, D7, D11.

Not required: M27, X1, X13, X34, Y17 and Y18. The lens judged them log-only, invalid or practically equivalent.

### 10. The automatic hold can write inside connect()'s boot wait (D-4 minor)

**Problem.**
- `connect()` starts the reader before its 5 s pause (`krabby_mcu.py:1188-1192`).
- `_on_cal_line` and `_automatic_hold` (`:1336-1392`) check neither the connect phase nor freshness.
- `default_path/repro_connect_window.py`: with a stale `CAL LEFT MOVE RLKL curl` first and frames from 6 s, the writes are `[(0.15, b"~\nH\n"), (6.04, b"H\n")]`.
- That contradicts the connect docstring ("Nothing is written for at least CONNECT_MIN_WAIT_S") and `SETUP.md:376` ("writes nothing for 5 s after it").

**Fix.**
- A ready flag: True by default (an SDK that never connects is unaffected). `connect()` sets it False before starting the reader, and True once its frame wait has seen the first post-wait FRONT frame, before its H.
- While it is False, a matching line is logged at error level and kept in the CAL list as every CAL line is. There is no H, no "H sent" notice, and the 1 s re-arm clock does not start.
- After the first frame the normal rule applies: if the run is still printing, the hold goes then.
- **The bound, and why.** A run that really is going during the wait is not held early. It runs until connect()'s own H at the first post-wait frame, about 5 s after the open, as before round 6. FRONT prints frames during a run too, and on fw3 a run nobody feeds aborts itself within 0.75 s. The early H is given up because a matching line in the first seconds may be stale buffered bytes from a FRONT the open just reset, and an H then would land in its bootloader's first-byte window (F10).
- The docstring and `SETUP.md:376` stay true as written.

**Test.**
- The repro as a test: no write before the first post-wait frame, then exactly `H\n` from connect.
- START and MOVE lines arriving during the wait, with frames flowing: no write before the first post-wait frame, then exactly one `H\n`, and `calibration_live` is False after connect returns.
- A matching line after connect returns gets `~\nH\n`.

**Mutation.** The gate removed (today's code) must be killed.

### 11. The GUI label shows an ERROR during a run as a red failure (spec S-2 minor)

**Problem.**
- `cal_status_line([START, MOVE, "CAL ROBOT ERROR usage: C [legs]"])` returns the ERROR line (`krabby_mcu.py:1024-1041`), and `cal_line_state` maps ERROR to "fail" (`:1044-1054`).
- `_update_cal_status` (`app.py:1181-1190`) via `cal_status_text` (`:621-625`) therefore shows it in the fail colour while `run_live` is True. HOST_REVIEW_5 item 7 asked for it to be shown as a damaged line.

**Fix.**
- While a `CAL ROBOT START` has no end line after it, the GUI label shows a `CAL ROBOT ERROR` as a damaged line in the running colour: the text names it a damaged line and says the run goes on.
- Put the decision in a tk-free function next to `cal_status_line`, or in `calibration_logic.py`, and have the label use it.
- `cal_status_line` itself is unchanged (BC-5).

**Test** (tk-free).
- `[START, MOVE, ERROR usage]` gives state "running" and text containing "damaged line".
- `[ERROR usage]` alone gives "fail".
- `[START, ERROR, DONE]` gives "done".

**Mutation.** ERROR after START classed "fail" must be killed.

## Gates

1. **Baselines.** Before the first edit, build native, then run gate 2's suites and `tests/integration/firmware` at 62e60739. They must match the table above.
2. **Native first.** Configure `tests/native/firmware` into `build/native-firmware-tests` with the FETCHCONTENT dirs and run `make -C firmware test-native`, as `/tmp/claude-1000/s/164450040461/scratchpad/fw3v6/gates6b.sh` does (masked with `/tmp/claude-1000/s/164450040461/scratchpad/fw3v6/masked.sh`; copy both, since /tmp is wiped at boot). Result: **50/50**. Then run the Python suites masked and offline:
   - `python -m pytest -q tests/unit/firmware --timeout=60 --timeout-method=thread`: 1913 plus the new tests passed, 2 skipped, 2 errors.
   - `pytest tests/unit/ -q --timeout=60 --timeout-method=thread`: failure set identical to 62e60739's (818 lines).
   - `tests/integration/firmware`: 28 passed (plus any new non-zmq tests), the new serial_sdk test skipped for zmq, the same 4 zmq errors.
3. **tk stub.** Run `test_gui_calibration.py` and `test_battery_telemetry.py` with the import-only tkinter stub at 8593ccd0, 62e60739 and HEAD. Report the three failure sets; HEAD's must equal 8593ccd0's (12 stub errors, 0 failed).
4. **zmq stub.** Run `test_fw3_round7_serial_sdk.py` with the zmq stub at 62e60739 and at HEAD. For 62e60739, copy the new test file into a scratch checkout of 62e60739: it fails with `RuntimeError` after 18 s. At HEAD it passes.
5. **Reviewers' repros** against HEAD, not committed. Report each result line:
   - `repro_stale_jog.py` 0.5, 1.0 and 1.6;
   - `e2e_jog_stale.py` 0, 0.5, 0.9 and 1.7 (lib at `build/native-firmware-tests/krabby_sim_host/libkrabby_host.so`);
   - `repro_serial_sdk_real.py`;
   - `repro_knee_guard_sequence.py`;
   - `repro_connect_window.py`;
   - `repro_hold_race.py`;
   - `probes.py` P1, P2 and P4 (P3 belongs to item 8, which is deferred);
   - `test_probe_menu_silent.py`: it asserts today's bug, so it should now fail;
   - `race_m8.py gilrelease 400`.
6. **Byte-identical.**
   - `git diff --stat 62e60739 HEAD -- firmware/arduino tests/native firmware/Makefile bench firmware/gui/stm_adapter.py hal/server/jetson/krabby_mcusdk.py` prints nothing.
   - The same for `'firmware/fixround-outputs/*.hex' firmware/fixround-outputs/hallcal-1130/MANIFEST.md firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_5.md`.
   - `git rev-parse 62e60739:firmware/arduino HEAD:firmware/arduino` gives 980bf9d5 twice; `tests/native` gives 0b6e1b15 twice.
   - `sha256sum` of the hallcal-1130 hexes matches MANIFEST.
7. **Mutation.** Run each item's mutants in a scratch copy, never committed, and report killed or survived per item.
   - The reviewers' survivors are all in item 9, by id.
   - Items 1 to 7, 10 and 11 name new mutants.
   - Y13 (item 2) is killed today and must stay killed.
8. **Not run here:** the Tk wiring on real tk, the serial_sdk test on real zmq, and the isaacsim-marked tests. Give the reason for each.

## Commit and report

- Commit as you go on `feat/hall-calibration-end-detection-fw3`. Don't merge, push or archive.
- Commit this file byte-identical as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_6.md`.
- Add DECISIONS.md §15, "Host review 6 (HOST_REVIEW_6.md, on 62e60739) and what round 7 did", with one row per item, as §14 does. Correct §14 row 4's "end the hold silently" there, without editing §14.
- No new hexes. MANIFEST.md is unchanged.
- When you finish, SendMessage the host (`local_2285e09e-626d-4483-9a70-ab471bcf8514`) `DONE fw3 round 7 <HEAD>`. Include:
  - per item: the tests, and the mutants killed or survived;
  - the gate numbers against the baselines;
  - the three tk-stub failure sets;
  - the zmq-stub run;
  - the repro result lines;
  - the "not run here" list.
- Nothing touches hardware: no serial port, no flashing. No downloads or installs.

## Not this round

- **H6.** The laptop keeps its own yaw jog PWM.
- **Firmware findings.** These need firmware src: C2's HOME repeat, LL-1, LL-5, the BC-8 fixes 1-4, F7's limiter, F12's `wdt_` and F13's crawl rule.
- **The runner's fw3 port (FW3C-*).** That is another job.
- **The isaacsim-marked runs.** The host runs them later:
  - `test_hal_fullsim_serial_sdk.py`;
  - `test_krabby_mcu_sdk_jog_each_hal_joint_moves_only_its_isaac_dof`, the item 3 helper.
- **S-7 (item 8): no code change** until the laptop has checked `msvcrt.kbhit()` after a prefix.
- **Noted for a later round** (found by the fact-check; no finding yet). In the menu, a jog key pressed during the menu's own calibration while FRONT is silent logs "calibration aborted" and stops the watch, but sends nothing (`__main__.py:799-804`, then the silent return). The run goes on until frames return, the watchdog trips, or SPACE.
- **Unchanged rules:**
  - item 8's rule that a hip with no position does not block the new guard (the spec's choice, matching the firmware);
  - menu key 9's bare C at 128;
  - the refill decision.
  
  These are Nick's.
