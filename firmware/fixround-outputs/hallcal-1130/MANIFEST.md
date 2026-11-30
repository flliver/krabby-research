# hallcal-1130 (fw3): build-only hexes

These were built on the desktop build host on 2026-11-30. They are build-only: nothing was flashed, and no serial port was opened. Every build ran in a shell with no network and the serial devices bound to /dev/null.

**Source.** Branch `feat/hall-calibration-end-detection-fw3`, commit `f4bbe61b`; the hexes are committed in the commit after it.
- `firmware/arduino/arduino.ino` and `src/telemetry.cpp` are byte-identical to the base `9922c9e3`.
- The independent review ran two rounds. Round 2 judged the source ROBOT-READY. Its three low findings were fixed in `f4bbe61b` (DECISIONS.md §6).

**Version strings.** Each `.elf` was checked with `strings`, and `VER` replies with them:
- `KRABBY_FW_VERSION` = `hallcal-1130`;
- `KRABBY_FW_BRANCH` = `feat/hall-calibration-end-detection-fw3`;
- `KRABBY_FW_COMMIT` = `f4bbe61b-REV3` / `f4bbe61b-REV2`. F8: the pin revision rides in the commit token; match it by prefix.

They come from a temporary `firmware/arduino/version.h`: the three defines (`KRABBY_FW_VERSION`, `KRABBY_FW_BRANCH`, `KRABBY_FW_COMMIT_ID`) followed by the committed file's full contents, so the pin-revision logic survives. It was restored with `git checkout -- firmware/arduino/version.h` after each build; the committed file still reads "dev-local".

| File | Board | sha256 | Flash | RAM (static) | Free RAM (compile-time) |
|---|---|---|---|---|---|
| `hallcal-1130_rev3.hex` | PIN_REV 3 (quadrature halls) | `088fac28ba7492be415d0cea8759953d159199cd16a76d76e874aabc1e457a85` | 95,702 B | 4,905 B | **3,287 B** |
| `hallcal-1130_rev2.hex` | PIN_REV 2 (pots only) | `2a1f878a2ec7c12abe447ec810a57684f3361553fe80cbc5c3152bca58966e49` | 92,954 B | 4,883 B | **3,309 B** |

**Untagged comparison** (same commit, the committed "dev-local" `version.h`):
- Rev 3: 95,656 B flash, 4,863 B RAM, 3,329 B free.
- Rev 2: 92,908 B flash, 4,841 B RAM, 3,351 B free.

The tagged builds are 46 B larger in flash and 42 B in RAM, which is the version strings. Both tagged hexes stay above the 3,000 B free-RAM floor, which applies to the compile-time figure (owner decision F5).

The compile-time figure does not include heap objects. The sketch creates the six `LinearActuator`s and the `ActuatorManager` with `new`. fw3 adds about 7 B per actuator and about 40 B to the manager there.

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
| `ACTUATOR_SERIAL_LINE_TIMEOUT_MS` | 100 | the command ports' Stream timeout (D12) |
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
