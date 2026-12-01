# hallcal-1130 (fw3, round 3): build-only hexes

These were built on the desktop build host on 2026-11-30, late evening. They are build-only: nothing was flashed, and no serial port was opened. Every build ran in a shell with no network and the serial devices bound to /dev/null.

**These replace the round-2 hallcal-1130 build, which is superseded,** as round 2 replaced round 1:

| Round | Commit | Rev 3 sha256 | Rev 2 sha256 |
|---|---|---|---|
| 3 (this build) | `4746dd19` | `75bd0585…` | `19ee3b39…` |
| 2 (superseded) | `53f2788a` | `76a94cde…` | `a690ff4e…` |
| 1 (superseded) | `f4bbe61b` | `088fac28…` | `2a1f878a…` |

All three builds carry the version tag `hallcal-1130` and the same file names. Tell them apart by VER's commit token: `4746dd19-REV3` here. The GUI, menu and `firmware/scripts/single_joint_t.py` refuse a set whose three commit tokens differ, and all three print each board's commit. Acceptance step 0 requires `4746dd19` on all three boards.

**Source.** Branch `feat/hall-calibration-end-detection-fw3`, commit `4746dd19`; the hexes are committed in the commit after it.
- `firmware/arduino/arduino.ino` and `src/telemetry.cpp` are byte-identical to the base `9922c9e3`.
- This round answers the host's verification of f5655817 (HOST_REVIEW_2.md) and adds the laptop's `WARN T quiet stop` line. Its independent review (Fable, high effort, on b72c8b65) found no critical issue; its findings were fixed before this build (DECISIONS.md §10 and §11).

**Version strings.** Each `.elf` was checked with `strings`, and `VER` replies with them:
- `KRABBY_FW_VERSION` = `hallcal-1130`;
- `KRABBY_FW_BRANCH` = `feat/hall-calibration-end-detection-fw3`;
- `KRABBY_FW_COMMIT` = `4746dd19-REV3` / `4746dd19-REV2`. F8: the pin revision rides in the commit token; match it by prefix.

They come from a temporary `firmware/arduino/version.h`: the three defines (`KRABBY_FW_VERSION`, `KRABBY_FW_BRANCH`, `KRABBY_FW_COMMIT_ID`) followed by the committed file's full contents, so the pin-revision logic survives. It was restored with `git checkout -- firmware/arduino/version.h` after each build; the committed file still reads "dev-local".

| File | Board | sha256 | Flash | RAM (static) | Free RAM (compile-time) |
|---|---|---|---|---|---|
| `hallcal-1130_rev3.hex` | PIN_REV 3 (quadrature halls) | `75bd058571b976db3b9308541f405ffab55f5d0e77bbf2bc5b4dd3b02948569d` | 97,206 B | 4,915 B | **3,277 B** |
| `hallcal-1130_rev2.hex` | PIN_REV 2 (pots only) | `19ee3b39830c311c96d8e11b8450674ab81b5c4d1060ac0dfc036815b48256c8` | 94,456 B | 4,893 B | **3,299 B** |

**Untagged comparison** (same commit, the committed "dev-local" `version.h`):
- Rev 3: 97,162 B flash, 4,873 B RAM, 3,319 B free.
- Rev 2: 94,412 B flash, 4,851 B RAM, 3,341 B free.

The tagged builds are 44 B larger in flash and 42 B in RAM, which is the version strings. Both tagged hexes stay above the 3,000 B free-RAM floor, which applies to the compile-time figure (owner decision F5).

**Against round 2** (untagged): flash +472 B on Rev 3 (A2's relay and rate limit, B1, the quiet-stop WARN line and its flash strings), static RAM +5 B (the cut-C line's rate-limit clock and flag).

**The quiet-stop WARN line's RAM cost.** Static RAM: none (its pending flag is a spare `encFlags` bit, its strings are in flash). Heap: 2 B per actuator for the signed error at the stop, 12 B per board.

**Heap.** The compile-time figure excludes heap objects. The sketch creates the six `LinearActuator`s and the `ActuatorManager` (with its `LegCalibration`) with `new`, so the base's heap is excluded too. fw3 adds about 18 B per actuator (108 B for six, the WARN line's 2 B included) and about 85-90 B to the manager and its sequencer there, **about 197 B in all**. The loop-activity stamp and the cut-C rate limit (about 10 B) are static and are in the compile-time figure. The base's heap is roughly 1 KB, so the true free RAM at run time is about 3,277 − 1,000 − 197 ≈ 2.1 KB on Rev 3, less the stack. **First-flash check:** watch for resets or garbled telemetry during C, keep-alive and V (the deepest stacks).

For reference, the base `9922c9e3` was 84,968 / 4,825 / 3,367 (Rev 3) and 82,152 / 4,803 / 3,389 (Rev 2), both untagged.

**Reproducible.** Each hex was built twice from the same tree, and the two copies are byte-identical (`cmp`).

## Decision constants (both hexes: the defaults; DECISIONS.md has the alternatives)

| Constant | Value | Decision |
|---|---|---|
| `KRABBY_HOST_WATCHDOG_ENABLED` | 1 | watchdog on |
| `KRABBY_HOST_WATCHDOG_TIMEOUT_MS` | 750 | D1 (alternative 1000) |
| `KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION` | 1 | D2, `cal=on` (alternative 0, exempt) |
| `HOST_WATCHDOG_KEEPALIVE_PERIOD_MS` | 100 | the documented `C KA` period |
| `KRABBY_STAND_HIP_T_MAX_EDGES` | 760 | D4, X1 (alternative 1059) |
| `KRABBY_KNEE_TRAVEL_PER_LEG` | 1 | D5, 3a per-leg quiet band ± 12 (alternative 0: 3b, 765-815) |
| `KRABBY_KNEE_TRAVEL_WARN_FAILS` | 1 | D6, F2 FAIL before the park (alternative 0: WARN) |
| `KRABBY_KNEE_FINAL_CURL_TOLERANCE_EDGES` | 40 | D7, unchanged (alternative 50) |
| `ACTUATOR_RAMP_MAX_CATCHUP_STEPS` | 6 | D8, time-paced ramp (5 PWM / 10 ms) |
| `ACTUATOR_ENC_KP` / `_SMALL_ERROR_EDGES` / `_SMALL_START_PWM` / `_SMALL_MAX_PWM` | 1.0 / 60 / 30 / 59 | D9 |
| `ACTUATOR_ENC_ERR_DEADBAND_EDGES` / `_STOP_EDGES` / `_MAX_REVERSALS` | 8 / 4 / 1 | D9 |
| `ACTUATOR_ENC_REST_MS` / `ACTUATOR_ENC_MAX_REST_RESTORES` | 500 / 3 | D9 (review F-4, N-3) |
| `ACTUATOR_ENC_MAX_CORRECTIONS` / `ACTUATOR_ENC_CORRECTION_REFILL_MS` | 3 / 2000 | D9 (host review A2; round-2 review F2) |
| `CAL_KNEE_PARK_HOME_FRAME_MAX_EDGES` | 304 | D5, the park window cap (host review A3) |
| `ACTUATOR_SERIAL_LINE_TIMEOUT_MS` | 100 | the command ports' Stream timeout, and the cut-short threshold for T, B, J and C (D12) |
| `CAL_FOLLOWER_LINE_WINDOW_START_MS` / `_END_MS` / `_STALE_TELEMETRY_MS` | 15 / 35 / 120 | D10 |
| `CAL_RESULT_REPEAT_MS` | 1000 | D10 |

## Build command

Run from the worktree root, once per revision, with `firmware/arduino/version.h` temporarily holding the three defines above it:

```bash
make -C firmware -o arduino-core -o fetch-libs compile-firmware ARDUINO_CLI=/home/nickmagus/krabby/fwtools/bin/arduino-cli PIN_REV=3
make -C firmware -o arduino-core -o fetch-libs compile-firmware ARDUINO_CLI=/home/nickmagus/krabby/fwtools/bin/arduino-cli PIN_REV=2
```

The output is `firmware/build/arduino.ino.hex`, copied out after each build.

## Toolchain

- arduino-cli 1.1.1 (commit fa6eafcb), with `arduino:avr` 1.8.8.
- Libraries in `~/Arduino/libraries`:
  - SparkFun Qwiic 6Dof LSM6DSO 1.0.4;
  - SparkFun Qwiic OLED 1.0.13;
  - SparkFun INA2XX 1.0.0;
  - **SparkFun Toolkit 1.2.1**, not the Makefile's pinned 1.2.0. Installing INA2XX pulls in the newest Toolkit as a dependency, the same as for hallcal-1125.

## Note

Rev 3 is the hall robot's board; flash Rev 3 on all three boards. `V` now tells the two hexes apart (`-REV3` / `-REV2`).

A mixed set is not supported. A hallcal-1125 follower would answer `C KA` and `C WDOG` with a calibration usage error. Hosts send those only after every board reported a `WDOG` line.
