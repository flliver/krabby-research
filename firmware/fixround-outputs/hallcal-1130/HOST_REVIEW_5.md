# REQ fw3: host review of the laptop's fw3 review, and round 6 (host tools and docs only)

From the host, 2026-12-08. Nick approved this round on 12-03 ("Send it"); it was held for the desktop's reboot. The host drafted it (opus·high), had it fact-checked against 8593ccd0 (fable·high: send with corrections), and applied the corrections.

**Base:** branch `feat/hall-calibration-end-detection-fw3` at **8593ccd0**. The hexes were built from 4746dd19.

**Inputs:**
- The laptop's `DATA fw3-review` (12-03). Its verdict: no firmware blocker, and its laptop gate exited 0. Its host-code findings are H1, H3, H4 and H6-H17 (there is no H2 or H5).
- The host's cross-check of that review, under `~/krabby/host-scratch-backup-20261203/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/fw3_review_xcheck/` (`summary.txt`, `all_results.json`). The desktop's /tmp was wiped at its reboot; that backup is the copy.
  - Confirmed: H1, H3, H7-H11 and H15-H17.
  - Partly confirmed: H12 and H14.
  - Not checked by the host: H4, H6 and H13.
  - Added findings: BC-1..10, F1-F10, F12-F14, F16 and N-1..N-3.

Item ids below are theirs.

## Scope

- **Host tools and docs only.** Expected files: `firmware/krabby_mcu.py`, `firmware/__main__.py`, `firmware/gui/app.py`, `firmware/gui/calibration_logic.py`, `firmware/scripts/single_joint_t.py`, `firmware/SETUP.md` and `firmware/fixround-outputs/hallcal-1130/DECISIONS.md`. New tests go in `tests/unit/firmware/test_fw3_round6_*.py`, following the pattern of `test_fw3_round5_sdk.py` and `test_setup_doc_fw3_round2.py`.
- **Byte-identical to 8593ccd0:**
  - `firmware/arduino/`;
  - `tests/native/`;
  - every `.hex` under `firmware/fixround-outputs/` (hallcal-1130 and hallcal-1125) and `hallcal-1130/MANIFEST.md`;
  - `firmware/Makefile` and `bench/`.
  
  No new hexes.
- **Wire:** no new command. The only new bytes are the `~\n` resync line (item 1).
  - The frozen sketch reads an unknown first letter up to its newline and drops it (`arduino.ino:829-835`).
  - Unknown letters do not feed the watchdog (`SETUP.md:347`).
- **Not tk-testable here?** Lift the logic into a tk-free function or class and test that. List the Tk wiring under "not run here"; the laptop runs the GUI tests with tk 8.6.

## Fix

### 1. A torn write: resync, and the Hold after it (laptop finding 11, BC-4, FW3C-3)

**Problem.**
- Every SDK write is one `ser.write` under `_write_lock`, at three sites:
  - `_write_line` (`krabby_mcu.py:1365-1369`);
  - the keep-alive (`:1087-1091`);
  - `V` (`:1408-1411`).
- The pyserial `write_timeout` is 0.5 s (`mcu_port.py:35-41`).
- Nothing records a write that raised or came back short. The keep-alive thread just stops (`:1179-1183`), and the next line from another thread runs on into the fragment. A torn `C` followed by `H\n` reads `CH`, a usage error, so **the Hold is swallowed** (cross-check, barec).

**Required.**
- At all three sites, a `write()` or `flush()` that raises, or a `write()` that returns an int other than `len(data)`, sets a resync flag under the write lock. A return of None counts as a whole write (FW3C-3; the existing test ports return None, `tests/unit/firmware/test_krabby_mcu.py:126-127`). The exception propagates as it does today.
- The next write of any kind starts with `~\n` in the same single `write()`, and then clears the flag. A `send_command_joints_hold()` after a torn write therefore writes exactly `~\nH\n`.
- **A pause before the resync (BC-4).** That next write goes out no sooner than 150 ms after the failed or short write returned. Reason: the J handler reads the joint name up to a space, not a newline (`arduino.ino:763-768`). A J torn before its space (`JFL`), then `~\nH\n`, then any line with a space, all inside 100 ms, reads as one name and swallows the Hold on all three boards (FRONT forwards the same bytes). After 100 ms the firmware judges the torn line cut short instead (`actuator_manager.h:841-852`, `:947-958`). Item 4 makes J a 10 Hz line, so this matters. By code reading, not sim-tested.
- Item 2's automatic hold always writes `~\nH\n`.

**Test.** Use a fake port that raises `SerialTimeoutException` after taking `b"C"`, and another that returns a short count.
- The next `send_command_joints_hold()` writes exactly `b"~\nH\n"`.
- A following T, J, B, `C WDOG` or keep-alive write begins with `b"~\n"`.
- After one clean write there is no prefix.
- A short `JFL` write, then `send_command_joints_hold()` at +10 ms: `~\nH\n` is written at +150 ms or later.
- Mutations it must kill:
  - no flag on a short count;
  - None treated as short (the existing suite fails);
  - the prefix on H only (the T case fails);
  - no pause before the resync (the J case fails).

**Keep.**
- One `write()` per line under one lock.
- The `C KA\n` text.
- No prefix when no write failed.

**NOTE (scope of the prefix).** The host's line names only the Hold. The laptop (finding 11) and FW3C-3 prefix every next write, and this item follows them; that includes the Hold.

**NOTE (not required).** BC-4 also asks for H to be sent twice. It is not in the host's list and does not close the torn-J case (the pause does), so it is not required here.

### 2. H14 + BC-5: an unrequested calibration, the GUI's run state, and the stale label

**Problem.**
- **The firmware runs it.** A bare `C` is a full SEEK+SWEEP of every leg at PWM 128 (`actuator_calibration_command.h:149-154`; `calibration_constants.h:20`). `C KA` feeds the run without aborting it (`calibration_command_dispatch.h:114-119`). Fed by `C KA` alone, the sim ran it 246 s to `CAL ROBOT DONE` (cross-check, BC-5).
- **The SDK only watches.** Its reader only records and logs CAL lines (`krabby_mcu.py:903-907`).
- **The GUI does not track it.**
  - `_cal_awaiting_end` is a class default of False (`app.py:742`) and is set only by the window's own C (`:1363`).
  - So `_calibration_in_progress()` (`:1206-1226`) is False during an unsolicited run: Neutral and Calibrate are not refused, and a jog does not arm the hip check (`:1155-1158`).
- **BC-5: the label goes stale.**
  - The label (`app.py:1131-1140`) shows `cal_status_line` (`krabby_mcu.py:756-766`), which returns the newest robot end line in the 512-line list (`:245`).
  - That list is cleared only by this window's C (`:1447`).
  - So after an earlier run, the label shows the old green `CAL ROBOT DONE` while a new run goes on.

**Required.**
- **SDK, a requested-run window.**
  - `send_command_calibrate` opens it just before its write (`:1444-1448`).
  - It closes 2 s after that run's `CAL ROBOT DONE|FAIL|ABORTED`, or after an ERROR or BUSY that arrives before START (item 7).
  - It also closes 2 s after the C write if no `CAL ROBOT START` arrived (`SETUP.md:371`, the stand-tool checklist's item 9).
- **SDK reader, outside the window.** A line matching `^CAL ROBOT START\b` or `^CAL (FRONT|LEFT|RIGHT|UNKWN) (PASS (SEEK|SWEEP)\b|MOVE |END |SENSOR |HOME |KNEE |PARK |JOINT )` triggers the hold:
  - it writes `~\nH\n` through the write lock, never while holding `_cal_lock`;
  - it logs an error;
  - it records a notice that a UI can show.
- **Never match** `PASS_DONE`, `FAIL`, `ABORTED`, `ERROR` or `BUSY`: a follower repeats its result line about 1 s later (`DECISIONS.md:261`; F6). The wider set is needed because PASS and the first MOVE can be lost (LL-5).
- **At most one automatic hold per second.** A matching line that arrives more than 1 s after the last automatic hold writes another (the first H may have been lost).
- **Keep the keep-alive running** (BC-9).
- **GUI.** A `CAL ROBOT START` with no robot end line after it is a live run, whoever started it.
  - While it is live, refuse Calibrate and Neutral. A nonzero jog keeps today's rule: it is sent, it aborts the run, and it arms the hip check (`app.py:1155-1158`, `SETUP.md:529`), for an unrequested run too. Hold All is never refused.
  - An unrequested run shows a red notice (unrequested calibration, H sent).
- **Ways out without an end line.** The live state and the requested-run window also end when this process writes an H (Hold All, the automatic hold), at `connect()` and at `close()`: an H aborts any run. Without this, a FRONT reset mid-run leaves Calibrate and Neutral refused until the GUI restarts, since the CAL list is cleared only by the next C (`krabby_mcu.py:1447`; `connect()` does not clear it, `:850-866`).
- **BC-5.** With a `CAL ROBOT START` in the list, `cal_status_line` returns a robot end line only when it comes after the newest START, otherwise the newest line. With no START in the list, today's rule stands (BUSY, `ERROR invalid request` and `FAIL <ROLE>: no SENS` print before any START, `robot_calibration.h:174-196`).

**Test.** Feed lines to the reader through a fake port.
- An unrequested `CAL ROBOT START ...` makes the port receive exactly `b"~\nH\n"` once.
- A lone `CAL FRONT MOVE FLKL curl` (its START lost) also gets the H.
- After `send_command_calibrate()`, the same lines get nothing.
- `CAL LEFT PASS_DONE SEEK` and `CAL LEFT ABORTED H` get nothing in three cases: 1-1.5 s after the SDK's own run ended; 3 s after it (window closed); and in a session that never sent a C.
- No START within 2 s of the C closes the window, and a later START gets the H.
- An unrequested MOVE 1.5 s after the first automatic hold gets a second `~\nH\n`; one 0.5 s after it gets none.
- START, then FRONT resets (no end line), then Hold All: Calibrate is allowed again.
- For the label, `cal_status_line([..., "CAL ROBOT DONE ...", "CAL ROBOT START ...", "CAL FRONT MOVE FLKL curl"])` returns the MOVE line.
- The GUI's run-state function is True after an unsolicited START (tk-free).
- Mutations it must kill:
  - no requested check (the own-run case fails);
  - MOVE dropped from the matcher (the lost-START case fails);
  - PASS_DONE added to the matcher (the repeat cases fail);
  - no 1-s re-arm (the second-MOVE case fails);
  - Hold All not ending the live state (the reset case fails);
  - `cal_status_line` restored to the old loop.

**Keep.**
- The GUI's own-run flow (`_cal_awaiting_end`, `refused_c_line`).
- No write from the reader in response to ERR or WARN lines (`krabby_mcu.py:921-930`).

**NOTE (how many H writes).** BC-9 asks for two `~\nH\n` writes about 50 ms apart. The host's line says one, and one per matching burst is required here, with the 1-s re-arm above for a run that keeps going.

**NOTE (keep-alive).** The cross-check's H14 fix says to stop the keep-alive that feeds the run. BC-9 says to keep it running: the H ends the run, and a stopped keep-alive would also latch the boards. This list follows BC-9.

### 3. H9 + F10: gate the keep-alive on a live reader and fresh frames, and let a reset FRONT boot

**Problem.**
- **The SDK's keep-alive.** `_keepalive_loop` (`krabby_mcu.py:1155-1190`) checks only the stop event, the `V` quiet flag and the heartbeat age.
  - It never checks `self.running`, `self.thread.is_alive()` or `last_feedback_ts` (set at `:915`).
  - The cross-check's harness got 11 `C KA` lines in 1 s with no reader and no telemetry.
- **The GUI's heartbeat.** The GUI beats on every poll (`app.py:1068-1070`). Stale telemetry only changes the status text (`:1106-1113`).
- **connect().** It sleeps 5.0 s (`:847-849`) and then writes H (`:872`), whatever FRONT has sent.
- **F10, the bootloader.** The stk500v2 bootloader (arduino:avr 1.8.8):
  - waits about 0.9 s for a first byte;
  - after any byte, stays in its loop while bytes keep arriving;
  - jumps to the sketch only after about 9.0 s with no byte.
  
  These figures were computed from the shipped bootloader hex, not measured. A `C KA` every 100 ms holds a reset FRONT there indefinitely.

**Required.**
- **Keep-alive gates.** A `C KA` goes out only when:
  - the reader thread is alive and `self.running` is set;
  - a telemetry frame arrived within a new frame-age limit (see the NOTE);
  - and today's gates pass.
- **Frame age on a monotonic clock.** Measure it on `time.monotonic()`, in a new field; `last_feedback_ts` (wall clock, `:915`) stays as it is. A wall-clock step must not make stale frames look fresh.
- **Pause and resume.** Log each once (FRONT silent: keep-alive paused so a reset board can boot). The thread resumes on frames; it does not exit.
- **connect().** Start the reader at open. Keep the 5.0 s wait as the minimum before the first write. After it, write nothing until a FRONT/UNKWN telemetry frame has arrived that was received after those 5.0 s. Boot lines and the `--- SYNC ---` banner do not count (`SETUP.md:363`): counted, they would let the callers' `C WDOG` ×3 and `V` go out before `setup()` ends.
  - Bound the wait at **16 s or more** after the open (9.0 s bootloader + up to 3 s election + 1.2-2.9 s IMU init, plus margin). Then send the H.
  - If no frame arrives: write nothing, stop the reader, close the port, set `last_error`, and return False, as a failed open does today (`:875-877`). The GUI, the menu, `single_joint_t`, the bench harness and the hal wrapper already stop on False. (Returning True would let every caller write `C WDOG` and `V`, which restarts the 9 s.)
  - `query_watchdog()` and `read_version()` write nothing while frames are stale.
- **While FRONT's frames are stale,** send nothing automatic:
  - the keep-alive;
  - item 4's jog re-sends and item 5's delayed zero;
  - the GUI's and menu's `C WDOG` re-checks.
- **The operator's Hold All, SPACE and ESC still write H.** The status line then says that this restarts FRONT's 9 s wait.
- **The GUI** shows the FRONT-silent state on its status line.

**Test.** Use a fake port with a controllable clock.
- (a) A dead reader thread gives 0 `C KA` in 1 s.
- (b) A last frame older than the limit gives 0 `C KA`. A new frame resumes them within one period.
- (c) A connect whose boot banner arrives at 3 s and first telemetry frame at 8 s writes no byte before the frame, then H.
- (d) A connect with no frame for 20 s writes zero bytes, returns False and closes the port.
- (e) Stale frames end the jog hold (item 4), and returning frames do not resume it.
- (f) A wall-clock step backwards with no new frame still reads as stale.
- Mutations it must kill:
  - the reader-alive check removed (a fails);
  - the frame-age check removed (b fails);
  - the fixed 5 s sleep followed by H restored (c fails);
  - the boot banner counted as the first frame (c fails);
  - frame age on `time.time()` (f fails).

**Keep.**
- `KEEPALIVE_PERIOD_S` 0.1, `KEEPALIVE_MAX_GAP_S` 0.25 and the 0.5 s heartbeat gate (`:333-343`).
- The `V` quiet flag.

Existing tests that expect H right after the 5 s sleep, or `C KA` lines with no reader thread or frames (for example `tests/unit/firmware/test_fw3_host_sdk.py` and about ten more files), are updated, not deleted; list them in the report.

**NOTE (frame-age limit).**
- The cross-check's H9 fix uses about 0.5 s.
- FW3C-1 (the runner) uses `link_silence_s` 0.6 s plus 0.3 s.
- The laptop's RX batch gaps reach 0.41 s.

Pick a value in 0.5-0.9 s and justify it.

**NOTE (port open).** The host's line says the host sends nothing for more than 9 s after a reset at port open. The F10 cross-check gives about 0.9 s for the first byte after a reset, and the 9.0 s hold only once a byte has arrived; connect's 5 s sleep already clears the first window. Keeping the 5.0 s wait clears the first-byte window; waiting for a telemetry frame after it covers a FRONT held in its bootloader, which then gets more than 9 s of silence.

**NOTE (operator H).** FW3C-7 keeps the operator's H. The F10 cross-check says any byte, an emergency H included, restarts the 9 s. This list keeps the operator's H and adds the warning.

### 4. H11: a GUI jog must not outlive its button

**Problem.**
- The jog buttons bind only `<ButtonPress-1>` and `<ButtonRelease-1>` (`app.py:336-346`). `_start_jog` (`:374-376`) sends one `J` at `JOG_PWM` 200 (`:62`).
- Nothing re-sends it, and there is no `<Leave>`, `<FocusOut>` or lost-grab handler.
- The firmware keeps the last `J` (`manualDrive`, `actuator_manager.h:439-454`), and the keep-alive keeps the watchdog fed. So a lost release leaves the joint driving.

**Required.**
- While a button is held, re-send the same `J` every 100 ms or so through `_jog_joint` (`app.py:1142-1158`), so that `jog_gate` and item 8 run each time.
- Stop the jog (send `J<name> 0`, plus item 5's repeat) on:
  - `ButtonRelease`;
  - `<Leave>`;
  - the toplevel's `<FocusOut>`;
  - a re-send tick that finds the button no longer pressed (a lost grab);
  - a gate refusal (a 0 always passes `jog_gate`).
- **Other things that end the hold.** Each of these ends it; none pauses it:
  - **any H this process writes** (Hold All, the reader's automatic hold of item 2). It ends every hold before the H is written, with no `J<name> 0` (the H stops every joint);
  - **stale frames** (item 3), with nothing sent.
- **After the hold ends,** for any reason, no nonzero `J` goes out until a new `ButtonPress`. Without this, a hold state that survives (release and Leave both missed, or Hold All from the keyboard) sends the `J` again 100 ms after Hold All. Today H sticks because one `J` is sent per press (`app.py:374-376`, `:1160-1169`).
- **A stop event with no hold active** (`Leave`, `FocusOut`, a tick) sends nothing: any J line, a 0 included, aborts a calibration run (`arduino.ino:760`).
- Put the logic in a tk-free class that the Tk bindings call.

**Test (tk-free).**
- A press sends `J<name> -200` at t0, and the same line again every 0.1 s.
- Leave, focus-out and a lost press each send `J<name> 0`, and no nonzero line follows.
- A gate refusal mid-hold ends it with `J<name> 0`.
- Hold All during a hold: no nonzero line follows the H.
- Frames go stale and come back: no nonzero line until a new press.
- FocusOut with nothing held sends no line.
- Mutations it must kill:
  - no re-send;
  - Leave not wired to the stop;
  - Hold All not ending the hold;
  - stale frames pausing the hold instead of ending it.

**Keep.**
- `JOG_PWM` 200.
- `jog_gate`'s rule that a 0 always passes (`calibration_logic.py:807-810`).

### 5. H16: repeat the release

**Problem.** A release sends `J<name> 0` once: `_stop_jog` (`app.py:378-380`) calls `_jog_joint` (`:1142-1158`), which calls `send_command_jog` (`krabby_mcu.py:1356-1363`). One lost line leaves the joint driving at PWM 200.

**Required.** After any stop from item 4 that sent `J<name> 0`, send `J<name> 0` once more 150 ms later, unless that same joint is being jogged again by then. A press on another joint does not cancel it: a `J<A> 0` does not touch B (`actuator_manager.h:866-883`).

**Test.**
- A release gives two `J<name> 0` lines 150 ms apart.
- A release of A, then a press on B within 150 ms: A's second zero is still sent.
- A release of A, then a press on A within 150 ms: no zero after the new press.
- Mutations it must kill:
  - no delayed zero;
  - the delayed zero sent despite a new press on the same joint;
  - the delayed zero cancelled by a press on another joint.

**NOTE.** The cross-check's H16 fix also re-sends on the next poll while no button is held. The host's line says once, and once is required here.

### 6. H3: the Windows menu reads a key's scan code as a jog key, and board select is a 150 ms hold

**Problem: the scan code.**
- On win32, `_next_key` returns raw `msvcrt.getwch()` (`__main__.py:65-69`).
- `_read_keys` special-cases only `'\x1b'` (`:78-85`). So the `'\x00'` or `'\xe0'` prefix and the scan-code character after it are both stored.
- `is_pressed` (`:88-89`; the 150 ms `_HOLD_WINDOW` at `:61`) then makes the scan code a jog key at `JOG_PWM` 255 (`:55`, `:472-486`).
- With a fake msvcrt through the real `_read_keys`, the cross-check got:

  | Key | Result |
  |---|---|
  | Up | FRKL retract |
  | Del | FLHL retract |
  | F10 | FLHY retract |
  | F7 | FLKL retract |
  | Home | FRHL retract |
  | PgDn | FLKL extend |
  | Ins | FRHY extend |
  | Left | the K re-check |

**Problem: board select, on every OS.**
- Board select is `is_pressed("1")` / `is_pressed("2")` (`:472-475`).
- Only the last-pressed key repeats, so a held 1 lapses within 150 ms.
- So "hold 1, then Q" drives FRONT's FLKL instead of LEFT's RLKL after at most 150 ms.

**Required.**
- **win32 keys.** On `'\x00'` or `'\xe0'`, also consume the next `getwch()` and record nothing for the pair. Put this in a decoder that takes `getwch`/`kbhit` callables, so it can be tested on Linux.
- **Latched board select.** It stays until an explicit key changes it, and it is never held. Key repeats never flip it.
  - A change prints the new selection.
  - The next frame zeroes the joints of the board just left. The B frame already carries all 18 joints (`:484-486`).
  - The job chooses the scheme and documents it. One example: 1 and 2 toggle LEFT and RIGHT, none means FRONT, and both mean all 18, as today's mapping at `:474-475`.
- **Text.** Update the help line (`:395`) and SETUP's menu text (`SETUP.md:239`).

**Test.**
- Each pair in the table, fed to the decoder, records no key and leaves `_quit` unchanged. A plain `q` is still recorded.
- A typematic timeline:
  - 1 goes down at 0 and does not repeat;
  - q goes down at 0.30 and repeats every 33 ms until 2 s;
  - every frame drives RLKL and never FLKL.
- A selection change with q held: that frame zeroes the joint of the board just left.
- Mutations it must kill:
  - only the prefix consumed (Up records `h`);
  - selection taken from `is_pressed("1")` (FLKL from about 0.45 s).

**Keep.**
- The POSIX path (`:70-75`).
- ESC sends H and quits (`:527-532`).
- `JOG_PWM` 255.
- SPACE holds.

### 7. H15: a `CAL ROBOT ERROR` during a run is not the run's end

**Problem.**
- `cal_robot_finished` (`krabby_mcu.py:741-753`) returns True for ERROR.
- A damaged keep-alive during a run is Invalid. The firmware prints `CAL ROBOT ERROR <usage>` and leaves the run going (`calibration_command_dispatch.h:127-138`).
- The menu (`__main__.py:286-292`), the GUI (`app.py:1216-1225`) and `wait_for_seek` (`single_joint_t.py:143-145`) all take that line as the end. The GUI then lifts its Neutral and Calibrate refusal mid-run, and a jog no longer arms the hip check.

**Required.**
- One sequence-aware helper in `krabby_mcu`:
  - before a `CAL ROBOT START`, ERROR (and DONE, FAIL, ABORTED) ends the wait;
  - after START, only DONE, FAIL or ABORTED ends it;
  - an ERROR after START is logged and shown as a damaged line.
- Use the helper at the three sites above and in `cal_status_line`.
- `cal_robot_finished` keeps its signature for `arming_reason` (`calibration_logic.py:201-214`).
- Update the docstrings at `krabby_mcu.py:1440` and `single_joint_t.py:131`.

**Test.**
- `[ERROR usage]` gives ERROR.
- `[START, MOVE, ERROR usage, DONE]` gives DONE.
- `[START, ERROR]` gives None, with the GUI's run still live.
- Mutation it must kill: ERROR counted as an end regardless of START.

**NOTE.** The host's line says that `cal_robot_finished` ignores an ERROR that follows START. It is a one-line predicate, so the rule needs this helper instead.

### 8. F9: a host guard on knees while a hip is out

**Problem.**
- The firmware's HOST-1 mark is set only by a failed or aborted C (`noteHipsLeftOut`, `leg_calibration.h:2414`). A hip that was merely jogged past 560 is never marked.
- So the firmware's knee refusal (`actuator_manager.h:871-879`, uncurl only) does not fire.
- The host gates do not cover it either:
  - `jog_gate` sees only the pwm (`calibration_logic.py:800-813`);
  - `decide_neutral` checks the hips only when armed (`:300-322`).

**Required.** The following refuse a knee **uncurl** jog or a knee `T` while that leg's hall hip reads more than `HIP_STAND_LIMIT_EDGES` (560; `krabby_mcu.py:384`), with a note that names the hip:
- GUI jogs;
- the menu's B frame (`__main__.py:477-486`; on FRONT, key `a` is FLKL retract, which is uncurl);
- GUI and menu Neutral;
- `single_joint_t` targets.

The rest of the rule:
- An uncurl jog has the sign opposite to `JOINT_CURL_PWM_SIGN["KL"]` (`krabby_mcu.py:240-243`).
- Curl jogs pass.
- Neutral is refused whole when any hall hip reads past 560, armed or not.
- A hip with no position does not block the new guard (jogs, `T`, unarmed Neutral). The armed rule is unchanged: armed, a hip that is not known home, including one with no position, still blocks Neutral (`decide_neutral`, `calibration_logic.py:312-322`; `SETUP.md:234`).
- Compare edges, `round(pos × 1069)` as `HipStatus.edges` does (`calibration_logic.py:217-225`), not `hip_is_home` (which treats T 0.524 as out).

**Test.**
- FLKL uncurl with FLHL at pos 0.525 (561 edges) is refused, and at 0.524 (560) allowed.
- An FLKL curl with FLHL at 0.9 is allowed.
- FLHL with no position allows it.
- Armed, with FLHL at no position: Neutral is still refused.
- Neutral, not armed, with RRHL at 600 edges is refused.
- A menu frame with FLHL past 560 and `a` held carries FLKL 0.
- `single_joint_t FLKL=0.5` with FLHL at 600 stops before any `T`.
- Mutations it must kill:
  - `>=` instead of `>` at 560;
  - the sign check dropped (the curl case fails).

**NOTE (direction).** The host's line says "a knee jog or knee T", in either direction. The sources (F9's fix, and HOST-1's scope in HOST_REVIEW_1) name uncurl jogs and T, and the firmware refuses only uncurl, so this list follows the sources.

**NOTE (unknown hip).** The sources say nothing about a hip with no position. This list follows the firmware's "known past 560" (`SETUP.md:235`).

### 9. H10: the console must not freeze the reader

**Problem.**
- `krabby_mcu.py:25-30` calls `basicConfig`, which puts a stderr `StreamHandler` on the root logger.
- The reader logs every CAL line (`:906`), ERR line (`:926`) and WARN line (`:930`). With `KRABBY_MCU_RAW_RX` it also prints every line to stderr (`:899-900`).
- A Windows console with a QuickEdit selection blocks those writes, so the reader stops while the keep-alive keeps feeding the watchdogs.

**Required.**
- SDK log records and the raw-RX print go through a queue (a `QueueHandler` plus a listener thread), so neither the reader nor the keep-alive thread ever blocks on the console.
- On win32, the menu, the GUI and `single_joint_t` turn QuickEdit off at start: `SetConsoleMode` on the console input handle (`STD_INPUT_HANDLE`) with `ENABLE_QUICK_EDIT_MODE` (0x0040) cleared and `ENABLE_EXTENDED_FLAGS` (0x0080) set; check both flag values against the Windows API. It is a no-op elsewhere and when there is no console.

**Test.**
- With stderr replaced by a stream whose `write()` blocks on an Event, the reader still records 50 CAL lines within 1 s. Releasing the Event logs them all, in order.
- QuickEdit, with a fake `kernel32`: 0x40 is cleared and 0x80 set; off win32 nothing is called.
- Mutations it must kill:
  - no queue (the test times out);
  - 0x40 left set.

**Keep.**
- The log text and levels.
- The `KRABBY_MCU_RAW_RX` switch.
- Existing log-capturing tests pass.

### 10. H17: stale error and notice lines

**Problem.**
- `app.py:1104-1105` shows `Error: <last_error>` ahead of the connected and stale states.
- `last_error` is set by a keep-alive write failure (`krabby_mcu.py:1181-1182`) or a reader error (`:944`, `:949`), and is cleared only in `connect()` (`:851`).
- Hold All (`app.py:1160-1169`) leaves the notice. The notice clears only after 30 s without a new line (`:99`, `:1004-1019`).

**Required.**
- A write-failure error clears on the next successful write, or when the keep-alive restarts (re-check).
- A reader error stays: the reader is dead, and item 3 pauses the keep-alive.
- Hold All clears the notice once its re-check reports no board stopped.

**Test.**
- A keep-alive write raises, then the keep-alive restarts on a good port: the error is cleared.
- A reader error is not cleared by a later write.
- The notice-clearing decision, tested tk-free.
- Mutations it must kill:
  - the error never cleared;
  - the reader error cleared.

### 11. H7: the default calibration speed is 150

**Problem.**
- The GUI dialog defaults to `CAL_DEFAULT_PWM` (`app.py:658`), which is 128 (`krabby_mcu.py:178`).
- `single_joint_t --pwm` defaults to None (`single_joint_t.py:314`), so its `C SEEK` (`:262`) runs at the firmware's 128.
- Every C on this robot has run at 150 (laptop).

**Required.**
- A separate host constant of 150, used as the GUI dialog's default and as `single_joint_t --pwm`'s default, so the wire text is `C SEEK 150`.
- Help text and SETUP acceptance steps 4-5 name the speed.
- **Keep `CAL_DEFAULT_PWM = 128`.** It mirrors `calibration_constants.h:20`, and a test parses the header against it (`krabby_mcu.py:170-172`).

**Test.**
- The dialog's default constant is 150.
- The parser default is 150.
- `--on-table --seek` writes `C SEEK 150\n`.
- Mutation it must kill: the default back to None (the wire shows `C SEEK`).

**NOTE.** Menu key 9 still sends a bare `C` at 128 (`__main__.py:663-667`; text at `:421` and `SETUP.md:239`). The sources' H7 names only the GUI and `single_joint_t`, so key 9 is not changed here. Nick decides.

### 12. H8: a tolerated relay loss must not set the exit status

**Problem.**
- `poll_errors` (`single_joint_t.py:238-246`) collects every ERR line, including the `ERR FWD ... overflow` relay losses that `wait_for_seek` (`:146-154`) and `stopping_line` (`:274-281`) tolerate.
- The script then returns 1 whenever any line was collected (`:295-299`).

**Required.**
- Tolerated relay losses (`is_relay_loss`, before the first target) are printed as a separate count and give exit 0.
- Any other ERR line, or any ERR line after the first target, still gives 1.
- Update the docstring (`:27-28`) and `SETUP.md:509`.

**Test.**
- `ERR FWD LEFT: line overflow` during C SEEK, then DONE, and every target settles: rc 0, with the tolerated count printed.
- An `ERR WDOG ...` in the same place: rc 1.
- A relay loss after the first target: rc 1.
- Mutation it must kill: tolerated lines counted in the exit status.

### 13. Docs: H1, H4, H12 and H13 (SETUP.md)

- **H1.** The flash recipe (`:116-122`) gives `-b 115200` and avrdude's own verify (`:119`).
  - Add a LEFT line: `-b 117647 -D -V`, followed by a separate read-back compare (the laptop's pyserial byte-verify, `fixround-inputs/2026-11-28/calibration-summary.md:6`: 85,024 bytes, 0 mismatches).
  - Say that avrdude's own verify fails on LEFT every time, that this is the laptop's measurement (not checked on the host), and that `flash-remote` (Makefile `:216`, 115200) is not for LEFT.
- **H4.** Add a watchdog step after acceptance step 5 (the list is at `:503-510`; the laptop cited `:498-510`). On one knee per board:
  - hold a `T` target and keep the host silent for 2 s: expect `ERR WDOG <ROLE> no host command ...` (`:350`);
  - send a probe `T`: it must be refused by FRONT, whichever board's knee is tested (`ERR WDOG FRONT stopped: T refused, send H`, `:352`). After a follower trips, FRONT latches and its H re-arms the follower (N-1; `actuator_manager.h:1460-1475`), so the refusal names FRONT, not `<ROLE>`. By code reading; not run;
  - send H, and the joint moves again.
  
  For a LEFT or RIGHT knee expect `ERR WDOG <ROLE> no host command ...` and `ERR WDOG FRONT stopped: follower watchdog`, in either order (F4); for a FRONT knee, FRONT's trip line only. `C WDOG` shows state=stopped on FRONT only (N-1). Say that the laptop's tool has a check mode for this and that no in-tree tool does.
- **H12.**
  - `:202`: `--port` becomes `--device`. In the GUI parser (`gui/__main__.py:21-36`), the destination group is `--device`, `--serial-url` or `--stm`; there is no `--port` (the parser also has `--virtual`, `--baud` and `--debug`).
  - `:503`: a record older than hallcal-1125 is rejected; a hallcal-1125 record loads (`:215`). Step 4's full calibration still runs, for its KNEE travel and JOINT checks.
  - `:16`: on Windows the menu uses msvcrt (`__main__.py:3`, `:65-69`).
- **H13.** At step 0 (`:504`), say:
  - the bench harness is Linux-only: it uses `sudo` (`bench/krabby_bench/_harness.py:205`) and `/dev/tty*` (`:316`);
  - it cannot run on the Windows laptop;
  - its `hallcal_refuse_flash` refusal was reviewed, not run on boards.
  
  `bench/` itself stays unchanged.

**Test.** Doc tests pin:
- the LEFT line (`117647`, `-V`);
- no `--port` in the GUI line;
- the watchdog step's lines;
- the H13 sentence.

Mutation it must kill: `:202` reverted.

### 14. Docs: N-1, F4, F6, F1/N-3, F10 and D10's lost-lines list

These go in SETUP's watchdog section (`:350-352`), the stand-tool checklist (`:362-374`), `krabby_mcu.py`'s policy comment (`:396-470`) and DECISIONS D10 (`:264-268`).

- **N-1: after a trip, only FRONT stays latched.**
  - FRONT's H re-arms both followers (`holdRobotForWatchdog`, `actuator_manager.h:1460`; `noteHostCommand`, `:917`).
  - So `C WDOG` shows state=stopped on FRONT and state=idle on LEFT and RIGHT.
  - Use FRONT's state, or always send H.
- **F4: no "one trip line per board".** With two boards armed and the host silent, a host can see:
  - FRONT's line only;
  - both lines;
  - LEFT's line, then `ERR WDOG FRONT stopped: follower watchdog`.
  
  Lines can come in either order. Treat any `ERR WDOG` as robot stopped and send H.
- **F6: when an ABORTED line repeats.**
  - A follower's `CAL <ROLE> ABORTED <cause>` repeats about 1 s later when exactly one H reached it: a robot abort by T, B or J, FRONT's watchdog hold, or a robot failure.
  - It does not repeat after a host H, because FRONT sends that follower two.
  - A new run's START sends H first, which cancels a pending repeat.
  - Hosts ignore follower result lines outside a run.
  - **NOTE.** Laptop finding 6 says the old line can arrive inside the next C. The cross-check refutes that on the normal path (only an H lost on the UART allows it). The docs follow the cross-check.
- **F1/N-3: which follower lines are single-shot.**
  - HOME, both WARN home-moved lines, `WARN <j> stroke`, `nudged out` and `left out`, KNEE travel and JOINT are printed once (HOME at `leg_calibration.h:2239`).
  - Only PASS_DONE, FAIL and ABORTED repeat: once, at least `CAL_RESULT_REPEAT_MS` 1000 later (`calibration_constants.h:207`; `leg_calibration.h:2405-2409`).
  - Derive a lost home from telemetry: home = raw + min + pos·(max − min). For a hip that is raw + 1069·pos; for a knee, raw − S·(1 − pos). Expect ±1 edge while the joint moves, and for a hip also at rest (pos has three decimals). With no stored stroke (pos NaN) the formula gives nothing.
  - Take S from the KNEE travel line, from −min in the JOINT line, or from two frames.
  - A HOME line can legitimately be absent: a full C after a C SEEK in the same boot printed no knee HOME in the cross-check's sim.
- **F10.** Add a checklist item:
  - after a FRONT reset, the bootloader holds while bytes arrive and exits about 9 s after the last one (computed, not measured);
  - while FRONT is silent, write nothing automatic, and wait for FRONT's lines;
  - meanwhile the followers trip, and FRONT's boot H re-arms them (`arduino.ino:655-660`).
- **D10: lines that can still be lost.** Add:
  - all the single-shot follower lines above, plus SENSOR, END, MOVE, the PASS start line, `CAL <ROLE> BUSY|ERROR`, the `C WDOG` reply, the `ERR WDOG` trip line, `ERR STALL` / `ERR HOME` and `WARN T quiet stop`;
  - the lines printed at once, outside the status window (LL-5): the `C WDOG` reply, the follower trip line, SENSOR, PASS with its first MOVE, and abort lines.
  
  Quote the laptop's model rates as its own (not re-fitted): HOME lost about 0.22 per full C; the WDOG reply 3 % (74 B) to 5 % (90 B) with the IMU; the quiet stop about 6 % with the IMU. LL-1 and the 512-B ring stay open decisions (§5), with N-2's caveat for the ring.

**Test.** Doc tests pin:
- `state=idle` for the followers;
- the home formula;
- the 9 s;
- D10 naming HOME and the `C WDOG` reply.

Mutation it must kill: any one of those removed.

## Gates

1. Before the first edit, run gate 2's two suites and `tests/integration/firmware` at 8593ccd0 on this machine, and keep the three results as the baselines.
2. Item 3 changes `connect()` and the keep-alive for every SDK consumer, so run both:
   - `python -m pytest -q tests/unit/firmware --timeout=60 --timeout-method=thread` (`test-firmware.yml:55`);
   - `pytest tests/unit/ -q --timeout=60 --timeout-method=thread` (`test-unit.yml:88`; it covers `tests/unit/hal/server/jetson/test_krabby_mcusdk.py`).

   The new tests pass, with no new failures against the baselines. Run `tests/integration/firmware` too (for example `test_mcu_sdk_pty_jog.py`), or list it under "not run here" with the reason.
3. `make -C firmware test-native` (Makefile `:124`): 50/50, unchanged.
4. Byte-identical files.
   - Both of these print nothing:
     - `git diff --stat 8593ccd0 HEAD -- firmware/arduino tests/native firmware/Makefile bench`;
     - `git diff --stat 8593ccd0 HEAD -- 'firmware/fixround-outputs/*.hex' firmware/fixround-outputs/hallcal-1130/MANIFEST.md`.
   - By hash:
     - `git rev-parse 8593ccd0:firmware/arduino HEAD:firmware/arduino` prints the same tree id twice;
     - so does the same command for `tests/native`;
     - `sha256sum firmware/fixround-outputs/hallcal-1130/*.hex` matches `MANIFEST.md`.
5. Mutation: run each item's named mutants in a scratch copy, never committed, and report killed or survived per item.
6. Tk wiring that cannot run here goes under "not run here".

## Commit and report

- Commit on `feat/hall-calibration-end-detection-fw3` as you go. Don't merge, push or archive.
- Commit this file as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_5.md`.
- Add `DECISIONS.md` §14, "Host review 5 (HOST_REVIEW_5.md, on 8593ccd0) and what round 6 did", with one row per item, as §13 does. No new hexes, and `MANIFEST.md` stays unchanged.
- As in round 5, the host checks the result; no separate review round.
- When you finish, SendMessage the host (`local_2285e09e-626d-4483-9a70-ab471bcf8514`) `DONE fw3 round 6 <HEAD>`. For each item give the test and the mutation result, plus the gate numbers. For each NOTE, say which reading you implemented.
- As before: nothing touches hardware. No serial port, no flashing, no downloads or installs.

## Not this round

- **H6.** The laptop keeps its own yaw jog PWM.
- **Firmware findings.** These need firmware src: C2's HOME repeat, LL-1, LL-5, the BC-8 fixes 1-4, F7's limiter, F12's `wdt_` and F13's crawl rule.
- **The runner's fw3 port (FW3C-*).** That is another job.
