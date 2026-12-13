# Leg controller hardware

## Purpose

Electrical and interconnect contract for one leg controller PCB driving three joints over CAN-FD.

## Components

- **MCU:** **STM32G474RBT3** (LQFP-64), application + CAN-FD controller
- **CAN-FD:** **MCP2562FD-E/SN** transceiver, **FDCAN2** on the MCU
- **Motor bridges:** three **DRV8262** H-bridges (`U10`–`U12`), **PH/EN** strapped single-bridge per channel
- **Motor current limit:** **DAC7574** (**I2C** `0x4C`) programs **`M#_VREF`** per channel before motors leave sleep
- **Input power:** pack input via **XT30** (`VM`), **LM5069MM-2** hot-swap/limit, buck **LMR33620ADDAR** → logic **`3V3`**
- **Harness:** motor **XT30** ×3, sensor **JST-PH** ×3, **CAN-FD** daisy **JST-PH** ×2 (`U8`/`U9`)
- **Leg identity:** three **node ID** switches (`NODE_ID0`–`NODE_ID2`) — see [`PROVISIONING.md`](./PROVISIONING.md)
- Authoritative drawings: leg controller **`SCH-001`** schematic and **`BRD-001`** BOM under repo **`hardware/`**
- Control semantics: [`LEG_BOARD_CONTROL.md`](./LEG_BOARD_CONTROL.md)

## Critical points

- **Joint ↔ channel map (fixed on every identical PCB):** **`M1` = `hip_yaw` (index 0)**, **`M2` = `hip_pitch` (1)**, **`M3` = `knee` (2)**. Firmware and CAN telemetry use this order.
- **Committed bridge (profile B):** **DRV8262DDWR** ×3 — **`M#_PWM`** → EN, **`M#_DIR`** → PH, **`M#_SLEEP`**, active-low **`M#_FAULT`**, **`M#_IPROPI`**. Firmware **default profile B** for current **`SCH-001`** (`LEG_BOARD_CONTROL.md`).
- **Alternate bridge (profile A):** **STSPIN9P2x** dual-PWM + **EN** if a PCB spin substitutes silicon; same joint map **`M1`/`M2`/`M3`**.
- **Flash:** **128 KB** on **STM32G474RBT3** — application + OpenBLT must fit linker regions in `FLASH.md`.
- **Pack / VM rail:** actuator VM **`VM_PROTECTED`** after **LM5069**; per-channel fused feeds **`VM_FUSED_M1`**, **`VM_FUSED_M2`**, **`VM_FUSED_M3`** to each bridge.
- **Logic rails:** **`VOUT_3V3`** supplies MCU and signal conditioning; **`EN_5V`** gates board logic enable; **`CAN_5V_PASS`** feeds the transceiver segment (see schematic power tree).
- **Interlocks / safe disable:** bridge **`M#_SLEEP`** (active level per DRV8262/STSPIN datasheets), **`M#_FAULT`** inputs to MCU, **`LM5069`** shutdown on input abuse, firmware safe state in `LEG_BOARD_CONTROL.md` (all duties 0 and each bridge to its configured brake or Hi-Z state after 250 ms without `SET_DUTY`).
- **CAN-FD physical:** **`CANH`**, **`CANL`**, common-mode choke **`CANH_CHOKE`**, **`CANL_CHOKE`**; MCU **`FDCAN2_TX`**, **`FDCAN2_RX`** to **MCP2562FD**. **No 120 Ω termination on the PCB** — bus termination is **external** at each physical bus end (`CAN_PROTOCOL.md`). Daisy: one **4-pin** CAN harness through the board; schematic note requires **CAN connector pin 4** connected per **`SCH-001`**.
- **Status LEDs:** **`STATUS_LED`** (**`PC8`**) boot/identity; **`CAN_ACTIVITY_LED`** (**`PC9`**) toggles on CAN traffic (operator only).
- **FDCAN2 MCU pins:** **`PB12`** RX, **`PB13`** TX to **MCP2562FD**; transceiver **STB** tied **low** (always active — firmware does not gate standby).

### On-board vs off-board

| Function | On PCB | Off PCB (per joint harness) |
|----------|--------|-----------------------------|
| Position feedback | **`M#_POT_ADC`** conditioning | Pot wiper on linear actuator (`M#_POT` at **JST-PH 5p** `U14`/`U16`/`U18`) |
| Hall (optional) | **`M#_HALL_A_BUF`**, **`M#_HALL_B_BUF`** | Hall sensors `M#_HALL_A` / `M#_HALL_B` on harness |
| Current evidence | **`M#_IPROPI`** / **`M#_IPROPI_DRV`** (bridge profile B) | Motor current via bridge sense |
| Motor power | Bridge **`M#_MOTOR+`**, **`M#_MOTOR-`** | Actuator leads on **XT30** `MOTOR1`–`MOTOR3` |
| Pack power | **XT30** input, fusing, hot-swap | Robot battery harness |
| CAN | Transceiver + connectors **`U8`**, **`U9`** | Daisy to Orin host and adjacent leg boards |
| PCB temperature | **`PCB_TEMP_ADC`** | — |
| Leg identity | **`NODE_ID0`–`NODE_ID2`** (`PC13`, `PB4`, `PB5`) = switch **SW1.1–SW1.3** | Active-low (closed = pin low = bit set). **`NODE_ID0` / SW1.1 / `PC13` = bit 2 (MSB, weight 4)**, **`NODE_ID1` / SW1.2 / `PB4` = bit 1 (weight 2)**, **`NODE_ID2` / SW1.3 / `PB5` = bit 0 (weight 1)**; encodes leg **1–6** at boot (see below, `PROVISIONING.md`) |
| Qwiic IMU (optional) | **I2C1** Qwiic port | Off-board **Qwiic** 6-DOF module; **0 or 1** per robot (`ROBOT_SENSORS.md`) |
| Krabby screen (optional) | **I2C1** Qwiic port | **SparkFun Qwiic OLED** (SSD1306 **`0x3D`**); **0 or 1** per robot; UI from CAN mirror (`DISPLAY.md`) |
| Pack monitor (optional) | **I2C1** Qwiic port | **INA228** pack **`0x40`**, midpoint **`0x41`**; **0 or 1** per robot; **`QwiicBattery`** on CAN (`PACK_MONITOR.md`) |

- **Analog scaling:** pot and current signals route to **12-bit ADC** inputs named in schematic **`M#_POT_ADC`**; scaling constants live in `board/board_pins_stm32.c` derived from **`SCH-001`** divider values.
- **ADC channels (firmware order):** ADC1 `[0..2]` = M1..M3 **IPROPI**, `[3]` NTC, ADC2 `[4]` VBUS, `[5..7]` = M1..M3 pot (`PA7`, `PC4`, `PC5`). Each channel has its own IIR filter (shift from motor field 9 for pot and IPROPI, node field 3 for NTC and VBUS). The pot a joint uses is **`filtered[5 + m]`** (`m` = 0..2); the IPROPI current is `filtered[m]`.
- **IPROPI current (nominal):** 1.43 kΩ sense resistor (`R59`/`R60`/`R61`) and the DRV8262's nominal 212 µA/A mirror: `mA = ADC x 3300 x 10^6 / (4095 x 1430 x 212)`, so full scale (4095) reads about 10,885 mA. This is a datasheet-nominal scale, **not calibrated**; it feeds `STATUS_<n>` `J#_CURRENT_MA`.
- **Pot divider:** **1 kΩ** + **15 kΩ** series from **5 V**, **22 kΩ** to ground at ADC — full travel ≈ **3590** of **4095** counts (send raw ADC in telemetry).
- **Firmware pin map:** generate **`firmware/stm/board_pins.h`** from **`SCH-001`** pinout in **`hardware/`**; table below matches current schematic nets — reconcile PDF if the spin edits labels.

## Reference

### Key BOM MPNs (`BRD-001`)

| Designator | MPN | Role |
|------------|-----|------|
| `U6` | **STM32G474RBT3** | MCU |
| `U7` | **MCP2562FD-E/SN** | CAN-FD transceiver |
| `U1` | **LM5069MM-2/NOPB** | Input protection |
| `U3` | **LMR33620ADDAR** | `3V3` buck |
| `U10`, `U11`, `U12` | **DRV8262DDWR** (`SCH-001`) | Motor bridges (bring-up) |
| `U15`, `U17`, `U19` | **SN74LVC2G17DBVR** | Hall line buffers |
| `U8`, `U9` | **S4B-PH-K-S** | CAN daisy connectors |
| `U14`, `U16`, `U18` | **S5B-PH-K-S** | Sensor harness |
| Power/motor | **XT30PW-F** | `VM` in, `MOTOR1`–`MOTOR3` out |

| `U4` (typ.) | **DAC7574** | Per-motor **VREF** / current limit (program before **`M#_SLEEP`** high) |

Update MPN rows when **`BRD-001`** changes.

### Schematic net → joint function

| Net prefix | Joint index | `LEG_BOARD_CONTROL` joint | Host-facing role |
|------------|-------------|---------------------------|------------------|
| `M1_` | 0 | `hip_yaw` | Yaw linear actuator |
| `M2_` | 1 | `hip_pitch` | Hip pitch actuator |
| `M3_` | 2 | `knee` | Knee actuator |

Per joint **`#` ∈ {1, 2, 3}** (schematic motor index):

| Schematic net | Bridge profile A (**STSPIN9P2x**) | Bridge profile B (**DRV8262**, `SCH-001`) |
|-------------|-----------------------------------|------------------------------------------|
| Enable | `EN` | `M#_SLEEP` |
| Retract PWM | `PWM_L` / phase IN1 | `M#_PWM` + `M#_DIR` = retract |
| Extend PWM | `PWM_R` / phase IN2 | `M#_PWM` + `M#_DIR` = extend |
| Current sense | `ISENSE` (STSPIN) | `M#_IPROPI` |
| Driver fault | `nFAULT` | `M#_FAULT` |
| Position ADC | `M#_POT_ADC` | `M#_POT_ADC` |
| Hall edges | `M#_HALL_A_BUF`, `M#_HALL_B_BUF` | same |

### Node switch (leg identity)

Three switches `SW1.1`–`SW1.3` on `NODE_ID0`–`NODE_ID2`, active-low (closed pulls the pin low and sets the bit). Read at boot by the application (`board/board_pins_stm32.c`, from `uno-v0.3/App/Src/board.c`) and by OpenBLT (`uno-v0.3/Bootloader/main.c`), in the same order:

| Net | Switch | Pin | Bit | Weight |
|-----|--------|-----|-----|--------|
| `NODE_ID0` | SW1.1 | `PC13` | 2 (MSB) | 4 |
| `NODE_ID1` | SW1.2 | `PB4` | 1 | 2 |
| `NODE_ID2` | SW1.3 | `PB5` | 0 (LSB) | 1 |

`leg_id` = the 3-bit value. **Leg 1 = only SW1 position 3 closed** (value 1); leg 2 = position 2 only; leg 3 = positions 2 and 3; leg 4 = position 1 only; leg 5 = positions 1 and 3; leg 6 = positions 1 and 2. **0 (all open) and 7 (all closed) are unprovisioned:** no leg slice, no CAN handling or telemetry, motors off; the USB console still works and USB jog is blocked. OpenBLT uses `0x667 + value` (host → node) and `0x7E1 + value` (node → host) for its CAN IDs.

### CAN connector (daisy)

| Signal | Schematic net | Notes |
|--------|---------------|--------|
| CAN high | `CANH` / `CANH_CHOKE` | Through choke to transceiver side |
| CAN low | `CANL` / `CANL_CHOKE` | Through choke to transceiver side |
| Pin 4 | per **`SCH-001`** note | Required connection; do not leave floating |

### MCU pin map (`SCH-001`, motor + CAN)

| Signal | Motor 0 (yaw) | Motor 1 (hip) | Motor 2 (knee) | Peripheral |
|--------|---------------|---------------|----------------|------------|
| PWM | `PA8` TIM1 CH1 | `PA9` TIM1 CH2 | `PA10` TIM1 CH3 | **TIM1** ~20 kHz; enable **MOE** before output |
| DIR | `PB0` | `PB1` | `PC1` | GPIO |
| SLEEP | `PB10` | `PB15` | `PB14` | GPIO; pull-down holds off through reset |
| FAULT | `PC14` | `PC15` | `PB11` | GPIO in, active low |
| POT ADC | `PA7` | `PC4` | `PC5` | **ADC2** |
| Hall A | `PA5` | `PC7` | `PB2` | **TIM2** CH1 / **TIM3** CH2 / **TIM5** CH1 encoder |
| Hall B | `PB3` | `PC6` | `PC12` | **TIM2** CH2 / **TIM3** CH1 / **TIM5** CH2 encoder |
| CAN | `PB12` RX, `PB13` TX | — | — | **FDCAN2** |
| Node ID | `PC13` (bit 2), `PB4` (bit 1), `PB5` (bit 0) | — | — | Switches, active-low; see *Node switch* above and `PROVISIONING.md` |
| I2C (DAC + Qwiic) | `PA15` SCL, `PB7` SDA | — | — | **I2C1** — **DAC7574** `0x4C`; **Qwiic** chain: IMU, OLED, other (`DISPLAY.md`, `ROBOT_SENSORS.md`) |
