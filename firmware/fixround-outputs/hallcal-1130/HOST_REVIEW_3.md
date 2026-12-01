# REQ fw3: host verification of d3a8382b (round 3), and a host-only round 4

From the host, 2026-11-30. Branch `feat/hall-calibration-end-detection-fw3` at d3a8382b; the hexes were built from 4746dd19. I verified it in `/tmp/claude-1000/-home-nickmagus--claude-spares-spare-W8rBDM/b9ac988c-3c43-4850-a4f3-6306b40c8320/scratchpad/fw3_verify/` (`wt3_gate`, `wt3_rev`, `wt3_mut`). The summary is `wf3_summary.txt`, and the harnesses are under `scratch3/`.

## Result: the firmware and hexes are accepted

- **Every gate number reproduces**, offline and masked:
  - native 50/50 in both builds;
  - coverage 97.9 % / 94.2 %;
  - sketch regions 150/150 and 189/189;
  - Python 1593 / 2 / 2;
  - the AVR sizes;
  - both tagged hexes rebuild byte-identical to `75bd0585…` (Rev 3) and `19ee3b39…` (Rev 2), with `4746dd19-REV3` / `-REV2`.
- **Fix check (opus·high).** A1-A5, B1-B5, every C bullet and the WARN line are in the code. F4 was kept on purpose, and F6 is by procedure.
  - A2's deviation is judged safe, and better than the literal fix: only an exact one-token KA or WDOG takes the path.
  - End to end in the three-board sim with the flashed VER string:
    - menu key 0 alone sends only T, and a blocked FLHL hits ERR STALL at 1.04 s;
    - Neutral with a jog key held is refused;
    - `single_joint_t` step 5 exits 0, with the WARN line logged.
- **Safety (fable·high, 11 harnesses).** No firmware path in round 3 moves a joint, blocks an H or leaves a jog running.
  - 13,040 cut C lines across five base states;
  - 600 fuzzed menu key sequences with no zero B between Neutral T's;
  - the WARN line is exactly one per stop.
- **Mutation (sonnet·high).** 23 of 24 mutants were killed, J0f and C2 included. The one survivor, C5 (the OLED stamp), is hardware-only and would fail safe.

So round 4 is **host tools and docs only. Don't touch firmware sources, and don't rebuild hexes.** MANIFEST stays at 4746dd19.

## Fix (host tools)

1. **The menu (S3-1, verified minor).** V or K pressed right after key 0 goes out while all 12 Neutral targets are live. Round 3's `only_if_needed` skips the zero frame, so releasing 0 no longer stops Neutral while V or K is held. That breaks the menu's own "no V while live" rule.
   - Track a "Neutral targets live" flag: set it when a Neutral T is sent, and clear it when a whole zero frame or an H goes out.
   - While the flag is set, the V, K, refused-9 and refused-0 branches send the whole zero frame first. Or refuse V and K while it is set, as for a held jog key.
   - Tests: tap 0, then V, and the zero frame must come before the V. The same for K.
2. **single_joint_t (DP3-1).** After ERR STALL a hip's position goes NaN, and `format_result` crashes with a ValueError. H is still sent, but step 5's main failure mode reads as a tool crash.
   - Treat a NaN end like None ("no position") using `math.isnan`, so the loop prints its own stop line and the ERR summary.
   - Test it with a NaN end on an HL joint.
3. **The bench harness (DP3-2).** Its default flash stage would overwrite hallcal boards with the S3 channel release.
   - Make `run_smoke` refuse to flash when any board reports a `hallcal-*` version, as it already does for dev-local.
   - In SETUP step 0, say that on hallcal boards it runs with `--skip-flash --skip-bringup` only.
4. **A test gap (from the fix check).** Widening A2's exemption to Invalid C lines survives every test. Add sketch-dispatch cases in which a late `C K` and a late `C WD` are refused. This is a test only; no firmware change.

## Fix (docs and report)

5. **The WARN line's units (R3-V1).** `err` and `tgt` are edges from home on the Hall hip and knee joints, and raw pot ADC counts on pot joints (the yaws). Bring the DONE report, the DECISIONS wire-changes bullet and the `krabby_mcu.py` comment into line with SETUP. The "target 60 or more away" advice applies to Hall joints only.
6. **WARN parsing advice for hosts (S3-2, verified minor).** A follower's quiet-stop lines can overflow FRONT's ring in a T hold, so later WARN lines can be lost or spliced. Document that the line is advisory, and give the parsing rule:
   - match it anchored at both ends: `^WARN T quiet stop ([A-Z]{4}) err (-?\d+) tgt (-?\d+)$`;
   - accept it only for a joint the tool holds, with `tgt` equal to its own target and `|err|` from 8 to 59;
   - confirm with telemetry (PWM 0);
   - never assume every stop gets a line.
7. **One stand-tool checklist (R3-V2).** Make SETUP's list canonical and have DECISIONS §3 point to it, or make the two identical. Include the 3 tries, the VER commit check against MANIFEST, and the WARN advice.
8. **A refused C repeated within 1 s (S3-4).** Document the host rule: treat no `CAL ROBOT START` within about 2 s of a C write as "not started", wait a second, and send again. Never wait for an end line without having seen the start.
9. **The dead-host bound (S3-3).** In SETUP and the stand-tool items, give host death to motors off as 0.75 s plus the 0.1 s read timeout, plus up to 0.6 s if a keep-alive is queued behind a V.
10. **The first press of key 0 (S3-5).** With a 500 ms OS key-repeat delay, the first press gets one short push before the stream becomes continuous, so ERR STALL comes about 1.5 s after the press. Note it for the acceptance step. No code change is needed.
11. **R3-V3 and R3-V4.**
    - Say the reviewer's b72c8b65 rerun matched the firmware-dependent numbers, and that the Python count was rerun on 4746dd19.
    - The C1 push margin of 0.25 s holds only at the default `c1_push_s` 0.5 s. A setting of 0.75 s or more trips the watchdog without a keep-alive.

## Gates

- Python `tests/unit/firmware` with the new tests, with no new failures.
- Native 50/50. The firmware is unchanged, and the A2 test is new.
- Confirm that `git diff 4746dd19 HEAD -- firmware/arduino` touches only tests (no sources), and that both committed hexes are byte-identical to d3a8382b's.
- One fable·high review of this round's diff.

Commit this file as `firmware/fixround-outputs/hallcal-1130/HOST_REVIEW_3.md`. When you finish, SendMessage `DONE fw3 round 4` with the branch, the HEAD, the gates and the items. Don't push or archive.
