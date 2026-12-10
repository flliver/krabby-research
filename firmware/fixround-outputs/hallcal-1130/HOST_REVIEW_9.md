# REQ fw3: host review of round 9, and round 10 (tests only)

From the host, 2026-12-10. The host drafted this from its review of round 9. A prototype (opus·high) and an adversarial check (fable·high) checked the draft against 526467ff, and both said "send with corrections". The host applied them. The adversary's search for further survivors added item 9 and two Ctrl-C cases to item 4. A second check built every case as worded here on a copy of 526467ff (all pass, and each named mutant fails its item's test) and read the list fresh; its wording points are applied. Every file:line below is at 526467ff.

**Base:** branch `feat/hall-calibration-end-detection-fw3` at **526467ff** (round 9, on 683360fe). The hexes were built from 4746dd19.

**Inputs:**
- **The review.** Five lenses ran on 526467ff: safety, spec, default path, mutation and tests. An adversarial verifier re-checked each finding. Where a lens and its verifier disagree on severity, this list uses the verifier's.
  - **No behaviour defect at any severity.** Every finding is a test gap, a reporting error or a docstring word.
  - Mutation: M9-1 to M9-5 verified medium; M9-6 and M9-7 verified, re-graded minor. Spec S9-1 and tests T9-1 are the same minor reporting error. Safety S9-1 was refuted. The host adds H-1, a docstring word (item 7).
  - The host's check of the draft of this list found eight more mutants that pass every existing test: five around SPACE, which pass items 1 to 6 too (item 9); two around Ctrl-C, which passed the draft's item 4 (item 4 now has the cases that kill them); and one cosmetic one (X9, under "Not this round").
- **Scripts and stubs.** The scripts are backed up under `/home/nickmagus/krabby/host-scratch-backup-20261208/fw3v6/`, written `$B` below:
  - `r9_mutation/mutate_host3.py`: the mutation lens's mutants. Each entry of its `MUT` dict is a list of (file, old text, new text). Each key is an id used here, then a hyphen and a description (for example `H1-false-space-toggles-owed`), so match the part before the first hyphen: `H1` is also the start of `H10` to `H19`. The anchors (`SPACE_FALSE`, `KB`, `KB_OLD`, `Z0`, `Z0_GATE_ANCHOR`, `N9`, `V0`, `KI`, `RESET`, `JOGANY`, `LOOP_OLD`) are defined above it. The file is a runner: it reads `sys.argv` and runs only its own test set, and gate 6 asks for all of both suites.
  - `r10_check/adv/defs.py` and `r10_check/adv/extra.py`: `defs.py` is `mutate_host3.py`'s anchors and `MUT` without the runner (the same 39 entries). `extra.py` adds the host's check's mutants, X1 to X10 and Y1 to Y3, to `MUT`; run it after `defs.py`, which defines the anchors it uses.
  - `r10_recheck/prove/test_fw3_round10_menu.py` and `test_fw3_round10_jog_hold.py`: the second check's build of items 1 to 6 and 9 as this list words them (34 tests). All pass at 526467ff, and each named mutant fails its item's test. You may start from them. They are the host's scratch: read each test against its item before you commit it, and drop the scaffolding (the `JOG_HOLD_MODULE` hook, the unused `KINDS` import). The first check's prototypes are in `r10_check/proto/` and `r10_check/adv/keep/test_adv_kill.py`.
  - `r9_verify_mutation/test_vprobe.py`: the review verifier's probes for M9-1 to M9-7.
  - `r9_safety/`, `r9_default_path/`, `r9_spec/`, `r9_tests/`: the other lenses' scripts.

  The stubs are `$B/mutation/stub` (tkinter) and `$B/default_path/stub/zmq.py`. /tmp is wiped at boot, so copy what you use.
- **Python.** The reviewers ran `/home/nickmagus/krabby/fwtest-venv/bin/python`, masked with `$B/masked.sh`.
- **The host's gates on 526467ff** (`$B/gates9.sh`, masked, offline). They reproduce your DONE numbers:

| Gate | 526467ff | 683360fe |
|---|---|---|
| `make -C firmware test-native` | 50/50 | 50/50 |
| `tests/unit/firmware` | 2229 passed, 3 skipped, 2 errors | 2153 / 3 / 2 |
| `tests/unit/` | 225 failed, 5883 passed, 142 skipped, 593 errors; failure set (818 lines) identical | 225 / 5807 / 142 / 593 |
| `tests/integration/firmware` | 28 passed, 108 skipped, 4 errors | 28 / 108 / 4 |
| tk stub (`test_gui_calibration.py` + `test_battery_telemetry.py`) | 262 passed, 12 errors (the same 12 ids as 8593ccd0) | 262 / 12 |
| All of `tests/unit/firmware`, tk + zmq stubs | 2570 passed, 12 errors | |
| zmq stub | `test_fw3_round7_serial_sdk.py` 1 passed; the `test_fw3_round8_*.py` files 76 passed; the `test_fw3_round9_*.py` files 76 passed | |

- **Byte-identity at 526467ff:** `firmware/arduino` is tree 980bf9d5 and `tests/native` is 0b6e1b15; the hexes match MANIFEST (75bd0585 Rev 3, 19ee3b39 Rev 2); HOST_REVIEW_7.md has md5 580d53f1e7fb869cc5001258b2f908f9 and HOST_REVIEW_8.md has md5 36897dd4252689880833a6de298a1351.
- Every repro in round 9's gate 5 gives its fixed line at 526467ff.

**Verdict: round 9 is not accepted, on five medium test gaps from the review. Checking this list found more of the same kind (item 9, and two more Ctrl-C cases in item 4). Round 9's product code holds. Round 10 adds tests and changes one docstring word; no behaviour changes.**

What holds:
- **Item 1.** Every owed zero's repeat comes 0.15 s after its own send returned or raised, on every path the safety lens drove: one, two and three owed joints, a short or raising `H`, a raise at each position, a stale spell, the real-time rig at four tick phases (0.150 s) and the three-board sim (0.151 s, PWM 0). The round-7 fuzzers, run as round 7 ran them, end with 0 live latches. With raising zero writes added, about 50 of 6,000 episodes end live, at 526467ff and 683360fe alike, each with two or more raised zero writes. An app-level enumeration (the real `app.py`, `JogHold` and SDK; 1,837,462 sequences to depth 5) gives no live latch and no `J` after a whole `H`.
- **Item 2.** Sweeps of 108,000, 164,640 and 387,072 scenarios, and 179,870 random deeper runs, give no query, `V`, `T` or `C` while an `H` is owed. 683360fe gives 45,552 and 119,824 on the first two. Under the real SDK, `K`, `V`, `0` and `9` after a short SPACE `H` put only whole `B` frames on the wire. No `H` is blocked or delayed.
- **The default path** (every `H` whole) is byte-identical to 683360fe: 24 menu cases under four SPACE answer sequences, round 8's default-path script, and the GUI's `JogHold` paths.
- **Mutation.** All 38 of your code mutants reproduce (37 killed; M8-1(b) survives and is equivalent: 0 trace differences in 3,000 random sessions). The doc mutants kill 32 of 32. The tests lens's own 17 mutants are all killed.
- **Scope and gates** match your DONE.

What fails: five places where the behaviour is right but no test would notice it change, four in round 9's new rule and one older. Each has a mutant that passes every test in `tests/unit/firmware` and `tests/integration/firmware` (2 failed, 2597 passed, 12 errors, the same as the unmutated copy; the 2 are `test_cam_hip_slave` tests that fail only in a slim copy without `parkour/`).

**How round 10 is accepted.** This round changes no behaviour, so the host's check will be the gates, the mutants named below, and one tests-lens review, not five lenses. Round 10 is accepted when all of these hold:
- the gates match;
- `git diff 526467ff HEAD` outside `tests/` and the two fix-round files is the one docstring line, and inside `tests/` it is the two new files and the one pin line, worded as item 7 gives it;
- each mutant gate 6 lists is killed by the test its item names, and item 7's doc mutant fails the pin;
- the new tests pass on 526467ff;
- the tests-lens review finds every Expect line of each item asserted by that item's test, for every key and every run the item names.

A new survivor found then on unchanged product code goes on a list for later, not into a round 11, unless it shows a behaviour defect.

## Scope

- **Change only these:**
  - new `tests/unit/firmware/test_fw3_round10_menu.py` and `tests/unit/firmware/test_fw3_round10_jog_hold.py`. They may import helpers from the round-8 and round-9 test files and from `test_main_menu_calibration.py`.
  - `firmware/gui/jog_hold.py`: item 7's one word, nothing else.
  - `tests/unit/firmware/test_fw3_round9_docs.py`: only the pin item 7 re-points.
  - `firmware/fixround-outputs/hallcal-1130/DECISIONS.md`: add §18 at the end. No test pins §18 this round.
  - `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_9.md`: new, this file byte-identical.
- **Byte-identical to 526467ff:** everything else. That includes `firmware/__main__.py`, `firmware/krabby_mcu.py`, `firmware/SETUP.md`, `firmware/gui/app.py`, `firmware/gui/stm_adapter.py`, `hal/server/jetson/krabby_mcusdk.py`, `firmware/arduino`, `tests/native`, the hexes, `MANIFEST.md`, `firmware/Makefile`, `bench/`, `HOST_REVIEW_5.md` to `HOST_REVIEW_8.md`, and every existing test file apart from that one pin.
- DECISIONS.md: add §18 at the end. Do not edit §17 or anything before it.

## Fix

Items 1 to 5 and 9 are the mediums, 6 to 8 the minors. Every menu case uses `_HoldAnswerMcu` as round 9's tests do; "the fake" below means `_HoldAnswerMcu(False)` with `_home_joints()` unless a case says otherwise. "The note" is `HOLD_NOT_WHOLE_REFUSED_TEXT`. `NOT_WHOLE` is round 8's "Hold (H) did not go out whole. Press SPACE again." "Held to the end" means as round 9's file says: the key stays down until the script ends, so the frame seen is the refused pass's own. "Sent" means a query, `V`, `T` or `cal` event; "nothing sent" means none after the case's first `("hold",)` unless the case names another. Each case runs for each of `K`, `V`, `0` and `9` unless it says otherwise.

### 1. Two lost SPACE `H` in a row (M9-1 medium; tests only)

A False SPACE sets `h_owed` (`__main__.py:692-693`). No test drives two False SPACEs; round 9's (d) covers False then True or None. Pressing SPACE again, as the note says, is how a second lost `H` happens.

- **Case.** SPACE (False), release, SPACE (False), release, then the key held to the end. Build the passes as (h)'s `_count_refusals` does (`initial_pressed={" "}`, then passes holding `""`, `" "`, `""` and the key), but in a helper of your own: `_count_refusals` reads the output itself and checks only after the first `H`.
- **Expect:** `NOT_WHOLE` printed twice; the note printed once; nothing sent after the second `("hold",)`.
- **Kills H1** (`h_owed = True` becomes `h_owed = not h_owed`, `:693`): the second False clears the state, and `K` sends its query, `V` its `V`, `0` its `T` and `9` its `C`.

### 2. A jog key held together with a refused key (M9-2 medium; tests only)

The refusals at `:712` (`K`), `:737` (`0`), `:792` (`9`) and `:849` (`V`) come before each key's own run-or-jog refusal, and the refused pass sends what an idle pass sends, so a jog key held with it keeps its frame (HOST_REVIEW_8 item 2). No test holds a jog key together with a refused key: every round-9 case releases the jog key first, and (e) holds a jog key alone.

- **(a) Idle.** SPACE (False), then `q` and the key held together to the end.
  - Expect: the note once; none of `RECHECK_REFUSED_TEXT`, `V_REFUSED_WHILE_LIVE`, `NEUTRAL_REFUSED_WHILE_JOGGING` and `CALIBRATE_REFUSED_WHILE_JOGGING` printed; the first event after the hold is the 18-joint jog frame with `FLKL` at `JOG_PWM`; nothing sent.
- **(b) A run, with the jog frame zeroed by the knee guard.** The fake with `_home_joints(FLHL=0.80)`, so the knee guard zeroes `FLKL`'s uncurl. `9` starts a run (the fake says START), SPACE (False), then `a` and the key held together to the end.
  - Expect: the note once; the first event after the hold is the whole 18-joint zero frame (it aborts the run); nothing sent.
  - Under the mutants nothing at all goes out after the hold until ESC's `H`: the old refusals call `send_jog_frame(only_if_needed=True)`, and a run leaves `prev_jog` empty.
- **Kills H2, H3, H4 and H5** (each key's refusal skipped while a jog key is held), **H6** (`K`'s refusal moved after `K`'s run-or-jog refusal) **and H7** (`9`'s refusal moved after its jog-key check). Each prints its old refusal text instead of the note in (a) and (b), and in (b) sends no frame at all before ESC's `H`.

### 3. `0` with the hips not home (M9-3 medium; tests only)

Every round-9 menu case builds its fake with `_home_joints()` (`test_fw3_round9_menu.py:28-31`), as HOST_REVIEW_8 asked, so the hip check (`neutral_gate`, `__main__.py:761`) always allows. Every SPACE arms that check (`:691`), and during a run the hips are out. So `0` after a lost `H` during a run, with the hips not home, is the usual case, and nothing pins its refused pass's frame.

- **Case.** `_HoldAnswerMcu(False)` with its default joints (`{}`: no hall hip has a position, which the hip check counts as not home). `9` starts a run (START), SPACE (False), then `0` held to the end. This case is for `0` only.
- **Expect:** the note once; the hip check's own note not printed; the first event after the hold is the whole 18-joint zero frame; nothing sent. The hip check's note has no constant: `neutral_refusal_message` in `calibration_logic.py` builds it, and here it begins "Neutral refused after Hold All: a hip may still be out. Not home: FLHL no position, ...". Assert that "a hip may still be out" is not in the output. (`NEUTRAL_REFUSED_WHILE_JOGGING` also begins "Neutral refused", so that prefix is not a safe marker.)
- **Kills H8** (`0`'s `if h_owed:` moved after the hip check): the hip check's note is printed instead, and nothing goes out after the lost `H` until ESC's `H`.

### 4. Ctrl-C's `H` (M9-4 medium; tests only; older than round 9)

`except KeyboardInterrupt: mcu.send_command_joints_hold()` (`:893-894`) is the only `H` on Ctrl-C: `close()` writes none (`krabby_mcu.py:2160-2177`). No menu test raises KeyboardInterrupt. HOST_REVIEW_8 said "ESC and Ctrl-C still send H and quit, as now", and only ESC is pinned (the review's H24, ESC's `H` skipped while owed, is killed in 10 tests, and ESC's `H` while FRONT is silent is pinned by round 9's (f)).

- **Case.** A step that raises KeyboardInterrupt from the fake sleep, after (i) a whole SPACE (`_HoldAnswerMcu(True)`) and (ii) a lost SPACE (`_HoldAnswerMcu(False)`, so an `H` is owed), each with FRONT fresh and with FRONT silent when Ctrl-C comes (the raising step sets `m.fresh = False` first): four runs. The fake's `close()` records nothing (`_FakeMenuMcu.close` is `pass`), so replace it on the instance with one that appends `("close",)` to the fake's events. This case does not run per key.
- **Expect, in all four:** `main()` returns without raising (wrap the call in `try`/`except KeyboardInterrupt` and `pytest.fail` there, so an escaping KeyboardInterrupt fails this test and does not stop the pytest session); exactly two `("hold",)` events, SPACE's and then Ctrl-C's; the last two events are Ctrl-C's `("hold",)` and then `("close",)`, and `close()` is called once.
- **Kills H25** (`except KeyboardInterrupt: pass`) in all four, **H14** (`if not h_owed:` before Ctrl-C's `H`) in both (ii) runs, and two of the host's (in `extra.py`): **X5** (`if not front_silent(mcu):` before Ctrl-C's `H`, `:894`) in both silent runs, and **X4** (the handler only sets `_ki = True`, and the `H` is written in the `finally` after `mcu.close()`) in all four.

### 5. A jog key does not clear the owed state (M9-5 medium; tests only)

Only a later SPACE whose `H` answers True or None clears `h_owed` (`:693`, `:709`). Round 9's (e) checks that the jog frame goes out, and nothing presses a refused key after the jog.

- **Case.** SPACE (False), `q` held one pass, released one pass, then the key held to the end.
- **Expect:** the first event after the hold is the jog frame with `FLKL` at `JOG_PWM`; the note once; nothing sent.
- **Kills H27** (at the top of the loop, `if h_owed and <a jog key pressed>: h_owed = False`): no note, and the key sends its query, `V`, `T` or `C`.

### 6. Each owed joint's repeat is timed from its own send (M9-6 minor; tests only)

Round 9's (b) and (c) slow only the first owed send (`_slow_first`, `test_fw3_round9_jog_hold.py:25`), as HOST_REVIEW_8 worded them, so a repeat armed from another joint's clock passes.

- **Case.** Round 9's `_two_owed(r)` (`test_fw3_round9_jog_hold.py:43`; not round 8's `_two_owed()`), then a helper of your own that makes each of the first two owed sends advance the clock 0.15 s (`RESYNC_S`) before its line is recorded, as `_slow_first` does, then one tick pays both, then the rig runs on (`r.run(0.6)`).
- **Expect:** the paying call sends `FLHL 0`, `FLKL 0` and then `FLHL 0` again, and no second `FLKL 0`. FLHL's repeat falls due exactly 0.15 s after its own zero, which is when FLKL's slow send returns, so the same `tick()` sends it: that is the rule, not S8-2. Over the run each joint gets exactly one repeat, 0.15 s to 0.20 s (one 0.05 s rig step) after its own zero. At 526467ff both gaps are 0.150 s.
- **Kills J1** (one clock read after the first joint's send, reused for every joint: `FLKL`'s repeat also goes out in the paying call, 0 s after its zero) **and J2** (every repeat armed from one clock read after the whole loop: the paying call sends no repeat at all, and `FLHL`'s comes 0.30 s after its zero).

### 7. Docs: `hold_all`'s "keeps the last J" (H-1 minor, the host's)

Round 9's item 3 (iii) changed "no H reached the boards" to "the H may not have reached the boards" in the `hold_all` docstring, and the host's list left the rest of that sentence: "and the firmware keeps the last J" (`jog_hold.py:155`). After "may not have reached", it should be "may keep", as the SDK's `send_command_joints_hold` docstring says (`krabby_mcu.py:2141`).

- **Fix:** `jog_hold.py:155`, "and the firmware keeps the last J" becomes "and the firmware may keep the last J". The line may run one character past the file's longest; leave it as one line.
- **Pin:** at `test_fw3_round9_docs.py:103` the sentence becomes "the H may not have reached the boards, and the firmware may keep the last J"; the id "3 hold_all docstring" stays.
- Leave `jog_hold.py:16` and `krabby_mcu.py:1287` as they are. They describe a hold that ended on stale frames, where no `H` went out and the firmware does keep the last `J`.
- **Doc mutant:** putting "keeps" back fails the pin.

### 8. Reporting (spec S9-1 = tests T9-1 minor)

Your round-9 DONE gave the +76 as `_menu.py` 43 and `_docs.py` 26. pytest collects 42 and 27 (with `_jog_hold.py` 6 and `_sdk.py` 1); the total is right. Give the corrected split in one line of the round-10 DONE, and give every count with its test set.

### 9. SPACE during silence, and SPACE held with a refused key (medium by the review's standard; the host's, found checking this list; tests only)

HOST_REVIEW_8 item 2: a SPACE whose `H` answers False sets the state, a SPACE whose `H` answers anything else clears it, and only `K`, `V`, `0` and `9` are refused. SPACE itself is never refused, even while FRONT is silent (round 6, item 3; `__main__.py:685-686`). Every round-9 case, and items 1 to 5 above, press SPACE alone with FRONT fresh. Five mutants pass every test, items 1 to 6's included. They are in `extra.py`:
- **X1** (`__main__.py:693`): `h_owed = True` becomes `h_owed = h_owed or not front_silent(mcu)`. A False SPACE during silence owes nothing.
- **Y2** (`:689`): `whole = mcu.send_command_joints_hold()` becomes `whole = False if (h_owed and front_silent(mcu)) else mcu.send_command_joints_hold()`. A SPACE during silence while owed writes no `H`.
- **Y3** (`:709`): `h_owed = False` becomes `h_owed = h_owed and front_silent(mcu)`. A whole SPACE during silence does not clear the state (this one fails safe: minor).
- **X2** (`:683`): `holding = is_pressed(HOLD_KEY)` becomes `holding = is_pressed(HOLD_KEY) and not (h_owed and is_pressed(RECHECK_KEY))`. SPACE and `K` held together while owed take K's refusal, and no `H` is written.
- **X3** (inserted before `:682`): `if h_owed:`, then `_rk = next((k for k in (RECHECK_KEY, "0", "9", "v") if is_pressed(k)), None)`, then `if _rk is not None:` with `refuse_while_h_owed(_rk)` and `continue`. SPACE held with any refused key while owed is refused, and no `H` is written.

The cases:
- **(a) The `H` lost while FRONT is silent.** One idle pass; then FRONT goes silent (`m.fresh = False`) and SPACE is pressed (False); on the next pass SPACE is released, FRONT is fresh again and the key is held to the end.
  - Expect: `NOT_WHOLE` once; the note once; nothing sent after the hold.
  - Kills X1: nothing is owed, and `K` sends its query, `V` its `V`, `0` its `T` and `9` its `C` once frames return.
- **(b) A whole `H` while FRONT is silent.** SPACE (False) with fresh frames; on the next pass SPACE is released, FRONT goes silent and the fake's answer becomes True (`m.h_answer = True`); SPACE again; then SPACE released, FRONT fresh and the key held to the end.
  - Expect: three `("hold",)` events in all (the lost one, the whole one, ESC's); `NOT_WHOLE` once; the note not printed; after the second hold exactly one sent event, the key's own.
  - Kills Y2 (the second SPACE writes no `H`) and Y3 (the state stays set: the note, and nothing sent).
- **(c) SPACE held together with a refused key.** SPACE (False), released one pass, then SPACE and the key held together to the end (the answer stays False).
  - Expect: `NOT_WHOLE` twice; the note not printed; two `("hold",)` events after the first (that pass's, then ESC's); nothing sent.
  - Kills X3 for every key, and X2 for `K`: the key is refused and SPACE's `H` is not written.

## Gates

1. **Baselines.** Before the first edit, build native, then run gate 2's suites at 526467ff. They must match the table above.
2. **Native first.**
   - Configure `tests/native/firmware` into `build/native-firmware-tests` with the FETCHCONTENT dirs, and run `make -C firmware test-native` as `$B/gates9.sh` does, masked with `$B/masked.sh`. The script's `B` points at the /tmp scratch, so set it to your copy.
   - Result: **50/50**.
   - Then the Python suites, masked and offline:
     - `tests/unit/firmware`: 2229 passed plus the new tests, 3 skipped, 2 errors;
     - `tests/unit/`: a failure set identical to 526467ff's (818 lines);
     - `tests/integration/firmware`: 28 passed, 108 skipped, 4 errors.
3. **tk stub.** At HEAD, `test_gui_calibration.py` and `test_battery_telemetry.py` give 262 passed and the same 12 `TestCalibrateDialog*` errors. All of `tests/unit/firmware` with both stubs gives 2570 passed plus the new tests, and the same 12 errors.
4. **zmq stub** at HEAD: `test_fw3_round7_serial_sdk.py`, the `test_fw3_round8_*.py` files and the `test_fw3_round9_*.py` files give 1, 76 and 76 passed, as at 526467ff, and the new files pass.
5. **The new tests on 526467ff.** Copy HEAD's two new files and its `test_fw3_round9_docs.py` onto a copy of 526467ff and run them with both stubs. Every new test passes: they pin behaviour 526467ff already has. The only failure is item 7's re-pointed pin.
6. **Mutation.**
   - Run each of these in a scratch copy of HEAD against all of `tests/unit/firmware` and `tests/integration/firmware` with both stubs:
     - H1, H2, H3, H4, H5, H6, H7, H8, H14, H25, H27, J1 and J2, exactly as `$B/r9_mutation/mutate_host3.py` defines them;
     - X1, X2, X3, X4, X5, Y2 and Y3, exactly as `$B/r10_check/adv/extra.py` defines them (after `$B/r10_check/adv/defs.py`).
   - Report killed or survived, with the killing tests. Each must fail at least the test its item names. A nonzero exit counts as killed only when the same tests pass on the unmutated copy.
   - Item 7's doc mutant.
   - Not these; they are equivalent or unobservable and get no test: H13 (ESC also sets `h_owed`: ESC quits at once), H15 (the helper calls `send_jog_frame(stop_neutral=True)`), H18 (the note printed after the frame) and M8-1(b).
7. **Byte-identical.**
   - `git diff --stat 526467ff HEAD` lists only the scope's files.
   - `git diff 526467ff HEAD -- firmware/gui/jog_hold.py` is the one docstring line.
   - `git diff 526467ff HEAD -- tests/` shows the two new files and the one pin line, and nothing else.
   - `git rev-parse` gives 980bf9d5 for `firmware/arduino` and 0b6e1b15 for `tests/native`; the hexes match MANIFEST.
   - HOST_REVIEW_7.md and HOST_REVIEW_8.md keep their md5s (580d53f1e7fb869cc5001258b2f908f9, 36897dd4252689880833a6de298a1351).
8. **No repros this round.** The product code does not change; the host re-runs round 9's gate 5 itself.
9. **Not run here:** the Tk wiring on real tk, the serial_sdk tests on real zmq, and the isaacsim-marked tests. Give the reason for each.

## Commit and report

- Commit as you go on `feat/hall-calibration-end-detection-fw3`. Do not merge, push or archive.
- Commit this file byte-identical as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_9.md`.
- Add DECISIONS.md §18, "Host review 9 (HOST_REVIEW_9.md, on 526467ff) and what round 10 did", with one row per item as §17 has. Do not edit §17. §18 must:
  - say round 10 adds tests and one docstring word, and changes no behaviour;
  - name the equivalent mutants (H13, H15, H18, M8-1(b));
  - record what "Not this round" leaves (M9-7, the note across a second lost SPACE, safety S9-1), with their reasons;
  - record how round 10 is accepted.
- No new hexes. MANIFEST.md is unchanged.
- When you finish, SendMessage the host (`local_2285e09e-626d-4483-9a70-ab471bcf8514`) `DONE fw3 round 10 <HEAD>`. Include:
  - per item, the tests, and the mutants killed or survived;
  - the gate numbers against the baselines, each with its test set;
  - gate 5's result;
  - the tk-stub and zmq-stub runs;
  - the "not run here" list;
  - item 8's corrected split.
- Nothing touches hardware: no serial port, no flashing. No downloads or installs.

## Not this round

- **M9-7 (minor).** A second refused key pressed while the first is still held prints the note again only once the first is released (mutant H33 survives). The note count with overlapping keys is a judgment call at HEAD too: hold `V`, add `K`, release `K` with `V` still held, and the note prints three times. A test would pin an arbitrary number. No change.
- **A refused key held across a second lost SPACE (minor, the host's).** Hold `K`, press SPACE with it (False again), release SPACE: the note is not printed again, since `K` was never released. A mutant that resets the note key on every SPACE (X9 in `extra.py`) prints it twice and survives. It is cosmetic, as M9-7 is: the key is refused either way and the frames are the same. No change.
- **Safety S9-1 (refuted).** A clock that raises in the owed loop's `finally` loses the joints not yet reached. The GUI's clock is `time.monotonic`, which does not raise, and the loop has the shape HOST_REVIEW_8 item 1 prescribed, as `_stop` has. No change.
- **The equivalent mutants** H13, H15, H18 and M8-1(b).
- **Everything under round 9's "Not this round" stays there.** That includes S-7: no change to `decode_win32_keys` until the laptop has checked `msvcrt.kbhit()` after a prefix.
