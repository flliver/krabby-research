# CAN field bus

## Purpose

CAN-FD link between the host and six leg controller nodes (three joints each).

## Components

- Two robot buses (`can0`, `can1`); bench sim on single **`vcan0`**
- Schema: **`../dbc/krabby.dbc`** v1.1.0, 37 messages (11-bit IDs, all frames FD)
- Host encode/decode: `firmware/stm/codec.py`, `ids.py`
- Firmware filters: `include/krabby/board_ids.h`

## Critical points

- **Link:** CAN-FD, up to **64-byte** payload, 1 Mbit/s arbitration / 5 Mbit/s data. The boards send with **BRS** and accept FD frames with or without it; the host sends with BRS unless `KRABBY_CAN_BRS=0` (`HOST_INTEGRATION.md`).
- **Bit timing:** **1 Mbit/s** arbitration, **5 Mbit/s** data (`can_setup_orin.sh`, `python-can` `fd=True`, FDCAN2 on board).
- **IDs:** **11-bit standard** only; numeric table below matches `krabby.dbc` and `ids.py`.
- **Topology:** three legs daisy-chained per bus; **120 Ω** at each bus end.
- **Bus assignment:** `can0` → **`leg_id` 1, 3, 5**; `can1` → **2, 4, 6** (`IDENTITY.md`).
- **Host TX:** every **`SET_DUTY`** is sent on **both** `can0` and `can1`; each board applies only its **`leg_id`** slice (six int16 duties in the 36-byte frame).
- **Commands:** one **`SET_DUTY`** (`0x100`) carries all **18** joint duties (scale **0.001**, **−1.0…1.0**). Per-leg **`CALIBRATE`** (`0x180 + leg_id`) starts on-board stall cal for joint **1, 2 or 3** (host CLI asks for `--yaw-ok` on joint 1; the firmware accepts it). The board ignores it unless a `SET_DUTY` stream is live and every duty in this leg's slice is 0.
- **Telemetry:** each node **`TELEMETRY_<leg_id>`** (`0x200 + leg_id`) at **50 ms**; **`STATUS_<leg_id>`** (`0x280 + leg_id`) at **50 ms**, sent just before it; **`BOARD_INFO_<leg_id>`** (`0x300 + leg_id`) at **1 Hz** (version + git commit).
- **Config:** **`CONFIG_REQUEST_<leg_id>`** (`0x400 + leg_id`) host → leg, **`CONFIG_REPLY_<leg_id>`** (`0x480 + leg_id`) leg → host: get / set / save / load / defaults on Denny's schema-4 config (below, `LEG_BOARD_CONTROL.md`). One request in flight per node.
- **Command timeout:** if no valid **`SET_DUTY`** arrives for **`watchdog_timeout` x 10 ms** (node field 1, default 25 = **250 ms**, range 1..255), the node stops: all three duties go to 0 and each motor takes its configured safe state (brake or Hi-Z), and **`STATUS`** reports **`CMD_TIMEOUT`**. The next **`SET_DUTY`** clears the flag and drives again (auto-resume; there is no ARM message on CAN). After boot the board stays off until the first **`SET_DUTY`**. A host that wants to keep the board alive while commanding nothing must stream zero-duty **`SET_DUTY`** frames.
- **Unprovisioned node:** node switch 0 or 7 (`HARDWARE.md`) means no leg slice: the board ignores every CAN command, sends no telemetry, and never drives (USB console still works).
- **Sim:** single **`vcan0`**, MTU **72**; same DBC (`VIRTUAL_CAN.md`).

## Reference

### Orin SocketCAN

| Interface | Legs (`leg_id`) |
|-----------|-----------------|
| `can0` | 1, 3, 5 |
| `can1` | 2, 4, 6 |

### Message IDs (hex)

| DBC name | CAN ID | Dir | Rate | Role |
|----------|--------|-----|------|------|
| `SET_DUTY` | `0x100` | host → all | per host tick | all 18 duties |
| `CALIBRATE_<n>` | `0x180 + n` | host → leg *n* | on command | joint 1, 2 or 3 (1 byte) |
| `TELEMETRY_<n>` | `0x200 + n` | leg *n* → host | 50 ms | hall, duty, pot, position, flags |
| `STATUS_<n>` | `0x280 + n` | leg *n* → host | 50 ms | node flags, per-motor flags, current, DAC code |
| `BOARD_INFO_<n>` | `0x300 + n` | leg *n* → host | 1 s | major, minor, patch, commit |
| `CONFIG_REQUEST_<n>` | `0x400 + n` | host → leg *n* | on command | config get / set / save / load / defaults |
| `CONFIG_REPLY_<n>` | `0x480 + n` | leg *n* → host | per request, plus end of calibration | result + value |

*`n` = **`leg_id` 1…6** (not `leg_index`).* The new IDs sit below `SET_DUTY` in CAN priority and clear OpenBLT's (`0x667 + switch` host → node, `0x7E1 + switch` node → host).

### `STATUS_<n>` byte map (24 B; bytes 20..23 reserved, zero)

| Bytes | Field |
|-------|-------|
| 0..3 | `uptime_ms` u32 LE |
| 4 | node flags: bit0 `READY` (no DAC/PWM or sensor error), 1 `NO_CONFIG` (page empty or invalid, defaults in use), 2 `CMD_TIMEOUT`, 3 `FAULT_LATCHED`, 4 `SENSOR_ERROR` (sticky, see below), 5 `NODE_INVALID` (never seen on CAN: an unprovisioned node is silent; USB only); 6..7 reserved |
| 5 / 6 / 7 | motor 1 / 2 / 3 flags: bit0 `ACTIVE` (applied duty nonzero), 1 `LOWER`, 2 `UPPER` (travel-limit state; only with limits on), 3 `INHIBITED` (a command is being held at 0), 4 `DRIVER_FAULT` (qualified nFAULT: an awake driver past its wake delay, remembered with the latch until a config write; an asleep driver's fault is not visible), 5 `POT_STUCK`; 6..7 reserved |
| 8..9, 10..11 | `J1_CURRENT_MA` u16, `J1_DAC_CODE` u16 |
| 12..13, 14..15 | `J2_CURRENT_MA`, `J2_DAC_CODE` |
| 16..17, 18..19 | `J3_CURRENT_MA`, `J3_DAC_CODE` |

Motor *m* is joint *m*. `current_ma` is nominal (`HARDWARE.md`); `dac_code` is the 12-bit DAC7574 code programmed (and read back) for the motor's `current_vref_mv`. **`FAULT_LATCHED` is sticky:** a driver fault on a driving motor, or on an idle motor held awake in brake, latches the whole board off (Hi-Z). No `SET_DUTY` clears it, zero-duty keep-alives included; only a reset or a config write (`SET`, `DEFAULTS`, `LOAD`) does. `SAVE` and `GET` do not. The write leaves every driver asleep (the DRV8262 fault reset); a driver fault that persists re-latches on the next drive. **`SENSOR_ERROR` is sticky the same way:** a sensor error the board reports latches it and keeps every motor off (Hi-Z) until a reset or a config write; a board still reporting it latches again at once.

### `CONFIG_REQUEST_<n>` (8 B) and `CONFIG_REPLY_<n>` (12 B)

| Message | Bytes |
|---------|-------|
| `CONFIG_REQUEST_<n>` | 0 `seq` u8 (echoed); 1 `op` u8; 2 `page` u8; 3 `field` u8; 4..7 `value` i32 LE |
| `CONFIG_REPLY_<n>` | 0 `seq`; 1 `op`; 2 `page`; 3 `field` (all echoed); 4 `result` u8; 5..7 reserved; 8..11 `value` i32 LE |

| `op` | Name | `page` / `field` / `value` |
|------|------|---------------------------|
| 1 | `GET` | page 0..3, field; `value` must be 0. Reply `value` = the field |
| 2 | `SET` | page, field, `value`. Validated as a whole dataset: on success the board disarms (drives off, Hi-Z), reprograms the DAC limits and clears `POT_STUCK` and the fault latch; reply `value` = stored value |
| 3 | `SAVE` | page, field and `value` all 0. Writes the config page (see SAVE rule) |
| 4 | `LOAD` | page, field, `value` all 0. Reloads the saved page (same busy rule) |
| 5 | `DEFAULTS` | page 0..3, or **255** = all pages; field and `value` 0 |

`SET`, `DEFAULTS` and `LOAD` leave the board not driving: CAN resumes on the next `SET_DUTY`.

| `result` | Meaning |
|----------|---------|
| 0 | OK |
| 1 | Format (an argument that must be 0 is not, or the frame is short) |
| 2 | Range (unknown op, page or field out of range, or the new dataset is invalid) |
| 3 | Disarmed (USB only) |
| 4 | Hardware (flash write or readback failed, DAC failed, DBANK=1) |
| 5 | No saved config (`LOAD` with an empty or invalid page) |
| 6 | Reboot authorization (USB only) |
| 7 | Busy: `SAVE` or `LOAD` refused because a duty is applied or a calibration is running |

**SAVE rule (one rule for CAN, USB and the end of a calibration):** a save runs only with every applied duty 0 and no calibration drive running; it forces Hi-Z during the flash erase. Otherwise it returns result 7 and nothing is written. A board with node switch 0/7 does not answer on CAN at all.

**End-of-calibration report:** a calibration that reaches both stops sends one unsolicited `CONFIG_REPLY` with `seq` 0, `op` 3 (`SAVE`), `page` = the joint (1..3), `field` 7, `value` = measured span (extended minus retracted feedback, signed), and `result` 0 (written and saved), 7 (fields 7/8 set in RAM but the save was refused: a duty was applied), 4 (flash error) or 2 (span below the minimum, or negative: nothing written). A host `SAVE` request always has page 0 and field 0, so this combination cannot be a reply to one.

### Leg / joint on wire

| `leg_id` | `leg_index` | Bus |
|--------|-------------|-----|
| 1 | 0 | can0 |
| 2 | 1 | can1 |
| 3 | 2 | can0 |
| 4 | 3 | can1 |
| 5 | 4 | can0 |
| 6 | 5 | can1 |

Joint **1 / 2 / 3** = **Y / H / K** on every node (`IDENTITY.md`). Signals **`L1_J1`…`L6_J3`** in `SET_DUTY`; per-leg telemetry uses **`J1_*`…`J3_*`**.

### Host observation path

HAL **`mcu_joints`** names stay on the Jetson edge (`hal_joint_names.py`). Policy may send **duty** on the `--stm` path (not radians on the wire). See `HAL_MCU_LAYER.md`.