# Leg board joint control

## Purpose

Per-leg STM32 firmware drives three linear joints and reports state on CAN. One merged firmware: Bruce's `krabby.dbc` protocol and sim twin, with Denny's drivers and safety features (command watchdog, travel limits, polarity, DAC current limit, flash config, USB console) ported into `core/` and `board/`.

## Components

- **`joint_id` 1/2/3** (Y/H/K) — motors M1–M3 (`IDENTITY.md`)
- **DRV8262** bridges, **DAC7574** current limit (`HARDWARE.md`)
- Potentiometer + signed Hall per joint when routed
- **`krabby.dbc`** v1.1.0: `SET_DUTY`, `CALIBRATE`, `CONFIG_REQUEST_*`, `TELEMETRY_*`, `STATUS_*`, `CONFIG_REPLY_*`, `BOARD_INFO_*` (`CAN_PROTOCOL.md`)
- `core/safety.c` (timeout, limits, polarity, latches), `core/config.c` (schema 4 + flash codec), `core/calibration.c` (stall calibration, any feedback source), `core/usb_console.c` (USB CDC)
- Polar semantics from `firmware/arduino/actuator_manager.h` (duty sign, stall timing)

## Critical points

- **Control loop:** joint sampling at **1 kHz**; CAN handled in the same loop.
- **Duty command:** each joint duty **−1.0…1.0** from this leg’s bytes in **`SET_DUTY`**; positive duty = increasing feedback (extend), negative retracts; magnitude → PWM **0…1000** (`send_pwm`). `output_reversed` (motor field 12) flips the electrical PH direction after the limit check.
- **No host position mode:** normalized position appears in **telemetry** only (computed from `calibration_min` / `calibration_max`); host does not send position setpoints on the bus.
- **Command timeout (stop):** if no valid **`SET_DUTY`** arrives for `watchdog_timeout` x 10 ms (node field 1, default 25 = **250 ms**, valid 1..255; 0 is rejected), SysTick sets all three duties to 0, puts each motor in its configured safe state (field 10: brake or Hi-Z) and raises **`CMD_TIMEOUT`** in `STATUS`. The next `SET_DUTY` clears it and drives (auto-resume; no ARM message on CAN). Boot stays off until the first `SET_DUTY`. Zero-duty `SET_DUTY` frames are valid keep-alives. The timer runs on the `now_ms` the app tick gets (`HAL_GetTick()` on the MCU, the sim clock in sim).
- **Limits and polarity (order):** for each motor the check runs on the logical duty first, then `output_reversed` is applied to PH. With `travel_limits_enabled` (field 11) set, a retract at or below `lower_limit` and an extend at or above `upper_limit` are held at 0 (the opposite direction stays allowed). Limits are in native feedback units, or normalized 0..65535 across `calibration_min..max` when `normalized_limits` (field 13) is set. `STATUS` `LOWER` / `UPPER` show the state; `INHIBITED` shows a command held at 0.
- **Pot-0 rule:** a pot reading of exactly 0 is not invalid. With limits on it counts as at-or-below lower: retract blocked, extend allowed. A pot at **4095** or more is invalid (railed or unplugged): with limits on, the motor is held at 0.
- **Stuck-pot latch (`POT_STUCK`):** for every motor whose `feedback_source` is the pot (limits on or off, calibration included, never encoder motors): an extend duty applied for the stuck time while the filtered pot stays at or below the stuck threshold stops the motor and latches `POT_STUCK`. It clears only when the pot reads above the threshold, on reset, or on a config write; a zero duty does not clear it. The threshold (`KRABBY_POT_STUCK_THRESHOLD_COUNTS` = 0 counts: the unplugged pot holds at exactly 0) and time (`KRABBY_POT_STUCK_TIME_MS` = 1000 ms) come from the 2026-12-13 step-0b bench readings (`core/safety.h`).
- **Fault latch (sticky):** a driver fault on a driving motor, or on an idle motor held awake in brake, latches `FAULT_LATCHED`: every motor goes Hi-Z. The latch holds through every `SET_DUTY` (keep-alives included) and clears only on reset or a config write (`SET`, `DEFAULTS`, `LOAD` over CAN or USB). `SAVE` and `GET` do not clear it. The config write clears the latch and leaves every driver asleep (Hi-Z), which is the DRV8262 fault reset. A driver fault that persists re-latches on the next drive (or brake wake). The board remembers a fault it saw (even a pulse shorter than one loop pass), so `STATUS` `DRIVER_FAULT` shows the faulting motor with the latch until the config write; an asleep driver's nFAULT is not visible, so after the write `status` cannot show a persisting fault until a driver is awake again. A latching fault disarms USB and aborts a calibration.
- **Board errors:** a DAC readback failure, or an ADC or PWM start failure, keeps the motors off (Hi-Z) and shows as not `READY`. **`SENSOR_ERROR` is sticky** like the fault latch: an ADC/encoder sensor error the board reports, even for one sample, latches it, and it inhibits every motor until reset or a config write (`SET`, `DEFAULTS`, `LOAD`), the same clear as the fault latch. If the board still reports the error after the write, it latches again at once.
- **Unprovisioned node:** node switch 0 or 7 (`HARDWARE.md`): no leg slice, no CAN handling, no telemetry, motors never drive, `NODE_INVALID`. The USB console still answers; USB ARM is refused.
- **Config over CAN:** `CONFIG_REQUEST` / `CONFIG_REPLY` (`CAN_PROTOCOL.md`) read and write Denny's schema-4 config one field at a time. A `SET` is validated as the whole prospective dataset; it disarms (drives off, Hi-Z), reprograms the DAC current limits and clears `POT_STUCK`, the fault latch and the `SENSOR_ERROR` latch. Nothing persists until `SAVE`.
- **SAVE rule:** a save (config `SAVE` over CAN or USB, or the end of a calibration) runs only with every applied duty at 0 and no calibration drive running; the board goes Hi-Z for the flash erase. Otherwise it returns result **7** (busy). The page is verified by reading it back; a failed write or readback returns 4.
- **Calibration:** host sends **`CALIBRATE`** with joint **1, 2 or 3** (host CLI requires `--yaw-ok` for 1). It works on whichever feedback the motor selects (pot or encoder) and needs a **live `SET_DUTY` stream** with every duty for this leg at 0: the host must keep sending zero-duty frames, because CALIBRATE does not refresh the command timer, a CALIBRATE without a live stream (or while any duty in this leg's slice is nonzero) is ignored, and silence, any nonzero duty for this leg, or a config `SET` / `DEFAULTS` aborts it. It drives extend at 0.6 duty until the feedback stalls, then retract, at the configured current limit (field 4, never overridden). **Stall** = the feedback moved less than the threshold (pot **8** counts, encoder **2** counts, from the 2026-12-13 step-0b bench readings) for 250 ms. Each phase has a **10 s** timeout. The drive ignores travel limits but keeps the invalid-sensor inhibit, stuck-pot check and fault stop. A span below the minimum (pot 410 counts, encoder 60 counts) or negative is not saved. On success it writes `calibration_min` / `calibration_max` (motor fields 7/8) and SAVEs. A calibration that reaches both stops ends with the unsolicited `CONFIG_REPLY` report (seq 0, op SAVE, page = joint, field 7, value = span, result 0 / 7 / 4 / 2; `CAN_PROTOCOL.md`). A negative span means positive duty decreased feedback: check `output_reversed`. The manual endpoints (`SET` fields 7/8, then `SAVE`) still work.
- **Encoders:** counts start at 0 every boot (no homing). An encoder motor’s `calibration_min/max` and limits are in counts from that boot’s zero, so start the joint fully retracted after a power cycle.
- **USB vs CAN:** the USB console (`usb_console.c`, Denny’s protocol; his `tools/krabby.py` and GUIs work over USB) is for bench use. On CAN only `krabby.dbc` and OpenBLT exist. A USB motor command needs a USB `ARM`. One owner drives at a time: ARM is refused (busy) while a `SET_DUTY` arrived in the last **1 s**; any `SET_DUTY` disarms USB; a USB ARM ends the CAN stream’s ownership without a `CMD_TIMEOUT`, so the CAN timeout never zeroes a USB-armed drive. USB has its own watchdog (the same `watchdog_timeout` from ARM or the last MOTOR; it disarms and needs a new ARM). USB drive goes through the same limits, stuck-pot, fault and inhibit path. ARM is refused while the fault latch is set. Node 0/7 blocks USB jog too.
- **Telemetry (50 ms):** per joint — raw hall, applied duty (logical sign), pot (12-bit), fault / calibrating / calibrated bits, **`position`** 0…1 (or NaN until calibrated). `STATUS_<leg_id>` goes out with it. See `krabby.dbc`.
- **Board info (1 s):** **`BOARD_INFO_<leg_id>`** — semantic version + commit (`core/version.h`).
- **Startup:** drivers asleep (`M#_SLEEP` low) → read **`node_id`** switch → config page load (defaults if absent) → DAC7574 current limit from config, with I2C readback (a mismatch or I2C failure = hardware error, never drives) → no motion until **`SET_DUTY`**. There is no independent watchdog (IWDG) in the merged firmware.
- **Hall:** both edges on both hall lines; signed 32-bit total; not comparable to Mega counts (`OVERVIEW` FAQ).
- **Not in `krabby.dbc`:** Qwiic IMU, OLED, pack monitor.
- **Host CLI (`krabby-firmware-stm`).** `--virtual` goes before the subcommand and uses `vcan0` (sim boards) instead of `can0` + `can1`. `--no-brs` (also before the subcommand, same as `KRABBY_CAN_BRS=0`) sends frames without the 5 Mbit/s data phase, for the Orin's built-in mttcan. Leg ids are 1..6.
  - `duty <leg> <y> <h> <k> [--duration S] [--no-final-zero] [--once]`: duties −1..1 for one leg (other legs held at 0). **A bare `duty` streams `SET_DUTY` at 50 Hz until Ctrl-C or `--duration`,** then sends one closing all-zero frame, because the board stops every motor 250 ms after the last frame. `--once` sends a single frame (the joint then stops by itself 250 ms later). `--no-final-zero` skips the closing zero so only the board's command timeout stops the joint: use it (or SIGKILL) for the timeout test rule. Example: `krabby-firmware-stm --virtual duty 1 1.0 0 0 --duration 2`.
  - **`duty` and `calibrate` share the bus with HAL:** `SET_DUTY` is one broadcast frame for all 18 joints, and both commands hold every other leg at 0. Do not run either while HAL or teleop is streaming `SET_DUTY`: the two senders would fight at 50 Hz. Any all-zero stream (an idle HAL included) is a valid calibration keep-alive, so a `CALIBRATE` frame is accepted then too.
  - `calibrate <leg> <joint> [--yaw-ok] [--timeout S]`: joint 1, 2 or 3; **joint 1 needs `--yaw-ok`** (the calibration sweeps the yaw to both stops). The board needs a live `SET_DUTY` stream, so the CLI sends **zero-duty keep-alives at 50 Hz** (all legs at 0) until the board's report arrives or `--timeout` (default 30 s) expires. It prints the end-of-calibration report: `OK` (span, saved), `BUSY_ARMED` (endpoints in RAM only, SAVE refused: run `config save`), `HARDWARE` (flash write failed), `RANGE_MODE` (span too small or negative: nothing written, check `output_reversed`), or "ended without a report" (aborted or the report was lost). Exit code 0 only for `OK`.
  - `config get <leg> <page> <field>`, `config set <leg> <page> <field> <value>`, `config save <leg>`, `config load <leg>`, `config defaults <leg> [page]` (no page = all pages): page is `0` / `node` or `1..3` / `motor1..motor3`; field is a number or a schema-4 name (`watchdog_timeout`, `current_vref_mv`, ...); `--timeout S` per reply (default 1). `set` writes RAM only (`config save` persists it). `save` and `load` are refused with `BUSY_ARMED` (result 7) while a duty is applied. `set`, `defaults` and `load` also clear a latched fault and a latched sensor error.
  - `status [leg] [--wait S] [--json]`: latest `STATUS_n` for one leg or all (node flags, per-motor flags, `current_ma`, `dac_code`).
  - `clear-fault <leg> [--timeout S]`: the fault latch is sticky, so this reads node `watchdog_timeout` (GET) and writes the same value back (SET), then prints `FAULT_LATCHED` from `STATUS` before and after. "After: no" means the latch is cleared and every driver is asleep, not that the driver fault is gone: a persisting fault re-latches on the next drive, and `status` cannot show it until a driver is awake. The same write clears a latched `SENSOR_ERROR`.
  - `telemetry [--wait S] [--json]`: latest decoded `TELEMETRY` / `BOARD_INFO`.
  - Timeout test: `krabby-firmware-stm --virtual duty 1 1.0 0 0 --duration 2 --no-final-zero`, then watch `TELEMETRY` duty fall to 0 and `STATUS` `CMD_TIMEOUT` rise 250 ms after the last frame.

## Reference

| `joint_id` | Letter | `joint_index` |
|-----------|--------|---------------|
| 1 | Y | 0 |
| 2 | H | 1 |
| 3 | K | 2 |

### Config fields (schema 4; `page` 0 = node, 1..3 = motor 1..3; `int32`)

Node page (0):

| Field | Name | Default | Valid | Notes |
|-------|------|---------|-------|-------|
| 0 | `watchdog_mode` | 0 | 0 | |
| 1 | `watchdog_timeout` | 25 | **1..255** | x 10 ms. Denny’s schema allowed 0 (disabled); the merge rejects it |
| 2 | `telemetry_ms` | 0 | 0 or 10..60000 | stored and validated; no consumer in the merged firmware (CAN rates are fixed) |
| 3 | `board_filter_shift` | 3 | 0..8 | ADC filter for NTC and VBUS |
| 4 | `ntc_beta` | 0 | 0..10000 | 0 disables Celsius |
| 5 | `ntc_nominal_ohms` | 10000 | 1..1000000 | |
| 6 | `ntc_pullup_ohms` | 10000 | 1..1000000 | |
| 7 | `ntc_nominal_mC` | 25000 | -50000..150000 | |
| 8..11 | reserved | 0 | 0 | |

Motor page (1..3):

| Field | Name | Default | Valid | Notes |
|-------|------|---------|-------|-------|
| 0 | `control_mode` | 0 | 0 | |
| 1 | `feedback_source` | 0 | 0..1 | 0 pot, 1 encoder (hall counts) |
| 2 | `report_mode` | 0 | 0..1 | 0 native, 1 normalized (USB console reports) |
| 3 | `current_limit_mode` | 0 | 0 | |
| 4 | `current_vref_mv` | 100 | 1..3000 | DAC7574 VREF per motor; compiled default is 100 mV, so set and SAVE it per actuator (step-0b bench: the YH8 on M2 moves from 200 mV and was measured at 1000 mV) |
| 5 | `lower_limit` | 0 | < `upper_limit` | native, or normalized if field 13 |
| 6 | `upper_limit` | 4095 | > `lower_limit` | with field 13: lower >= 0 and upper <= 65535 |
| 7 | `calibration_min` | 0 | < field 8 | native feedback units |
| 8 | `calibration_max` | 4095 | > field 7 | native feedback units |
| 9 | `adc_filter_shift` | 3 | 0..8 | pot and IPROPI filter |
| 10 | `safe_state` | 0 | 0..1 | 0 brake, 1 Hi-Z (zero duty and timeout) |
| 11 | `travel_limits_enabled` | 0 | 0..1 | |
| 12 | `output_reversed` | 0 | 0..1 | |
| 13 | `normalized_limits` | 0 | 0..1 | |

Node page fields 12 and 13 do not exist (a `GET`/`SET` there returns result 2). Saved images of schema 2 and 3 load and migrate (`FLASH.md`).

Drive polarity and profile details remain in `HARDWARE.md` and `firmware/stm/uno-v0.3/`.
