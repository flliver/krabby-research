# REQ fw3: host verification of b1f5f438 (round 4), and a tiny round 5 (SDK and docs only)

From the host, 2026-11-30. Round 4 checks out:
- items 1-11 and F1-F5 are in the code and docs;
- `git diff 4746dd19 b1f5f438 -- firmware/arduino` is empty, and both hexes are byte-identical to d3a8382b's;
- native 50/50 and Python 1638 / 2 / 2;
- the menu fuzz over 10,200 runs on each tree: 0 V, K or calibrate C with Neutral or a jog live, against 799, 1522 and 931 on round 3's code;
- 0 T, 0 nonzero B and 0 C with the keep-alive off;
- no new path that blocks an H;
- mutation: 17 of 18 killed.

Your `|err|` 4-59 deviation is **confirmed right** for the Hall joints. A sim probe gave 540 WARN lines with |err| 4-59, and no line for 1-3.

The summary and harnesses are under `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/fw3_verify/scratch4/`, including `verify-fixes/tgt_check.py`.

## Fix (SDK and docs only: no firmware, no hexes)

1. **The tgt rule can't be implemented as written for knees and yaws** (verified medium). SETUP item 10 and the `parse_quiet_stop_line` docstring say "the 3-decimal wire value times the stroke, truncated, then kept inside the insets". The board actually computes `tgt = lo + (long)(float32(val) * float32(hi - lo))` and then clamps it (`actuator_manager.h:404-414`):
   - hip: lo 0, hi 1069, clamp [8, 1059];
   - knee: lo −S, hi 0, clamp [−S+8, −25];
   - yaw: lo and hi are its saved pot limits, with no inset.

   Example: FLKL at T 0.508 with S 777 prints tgt −383. The documented rule gives a different number, so a parser built from the docs would drop every knee line.
   - Add an SDK helper, for example `expected_quiet_stop_tgt(joint, val, *, stroke=None, pot_limits=None)`, that replicates the board's float32 arithmetic and clamp.
   - Name where a host gets S: the knee's saved stroke from the C results, a KNEE/PASS line, or the EEPROM record readout. If S is unknown, the tool should match on joint plus PWM 0 alone.
   - Document acceptance as |tgt − expected| ≤ 1.
   - Unit-test it with: hip T 0 → 8, knee T 1 → −25, FLKL T 0.508 with S 777 → −383, a yaw case, and float32 rounding edges.
   - Pin the documented example numbers in a test. Mutant P2 survived.
2. **Ranges in the docs** (SETUP item 10 and the SDK):
   - Hall joints: |err| 4-59. On hardware a line can rarely print 3, or 60-61, because the second ISR read comes after the drive decision, or because of the ramp tick. A strict parser may drop those; the line is advisory.
   - Yaws (raw pot counts): |err| 10-29, rarely 9 or 30-31.
3. **The checklist omits the heartbeat** (minor, but it would break a stand tool). The SDK keep-alive is gated on the heartbeat by default (`heartbeat_max_age_s` 0.5). A tool that calls `start_keepalive_if_watchdog()` and never calls `keepalive_heartbeat()` sends no C KA. It then relies on T alone (gaps of up to 0.641 s logged) and gets spurious robot-wide ERR WDOG stops. Add to item 4: beat `keepalive_heartbeat()` from the tool's own loop at least every 0.5 s and around any blocking wait, as the menu's `_debounce` does, or pass `heartbeat_max_age_s=None` knowingly. Make DECISIONS §3's pointer list match.

## Gates

- Python `tests/unit/firmware` with the new tests, with no new failures.
- Native 50/50, unchanged.
- `git diff 4746dd19 HEAD -- firmware/arduino` stays empty.
- The hexes stay byte-identical.

No review round is needed for this size of change; the host will check it. Commit this file as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_4.md`. When you finish, SendMessage `DONE fw3 round 5`. Don't push or archive.
