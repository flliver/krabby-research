# HAL ↔ MCU boundary

## Purpose

Contract between **`hal/`** and leg CAN transport when **`--stm`** / **`KRABBY_MCU_STM`** is active.

## Components

- **`hal.client`:** `JointCommand`
- **`RobotDefinition.mcu_joints`** — eighteen HAL names
- **Serial:** `KrabbyMCUSDK` / `krabby_mcusdk.py` (radians → Mega PWM)
- **CAN (target):** `KrabbyStmMCUSDK` — duty on wire via **`SET_DUTY`**
- **Names:** `firmware/stm/hal_joint_names.py` — HAL name ↔ `(leg_id, joint_id)`

## Critical points

### Encoding split

| Backend | `JointCommand` on wire |
|---------|------------------------|
| Mega serial | Radians → PWM (**510** scale) |
| **`--stm`** | **Duty −1…1** per joint; **no** radian conversion in SDK |

### `KrabbyStmMCUSDK` (target)

- Build table from **`mcu_joints`** → `(leg_id, joint_id)`.
- **`apply_command`:** clamp to **±1.0**, scale by **`max_duty`**, one **`set_duties()`** → **`SET_DUTY`** per new command. The board stops 250 ms after the last `SET_DUTY` (auto-resumes on the next), so a command source must keep sending (zero duties included) while the robot is meant to be live.
- **Jetson HAL `--stm-max-duty`** (default **0.3**): full command (±1) maps to ±this duty. Raise it per robot for loaded runs. The library default (`KrabbyStmMCUSDK(max_duty=1.0)`, Isaac fullsim) is unscaled.
- **Idle zero:** the Jetson control loop sends one all-zero `SET_DUTY` after **200 ms** with no new command (override off, frozen stick, lost browser). The board's 250 ms timeout stays the backstop. 200 ms clears the fleet data channel's worst command gap (~70-140 ms on the bench); 100 ms cut in mid-drive.
- **`stop()` / `close()`:** one all-zero `SET_DUTY` on every bus that still works; a failed bus is logged and skipped. `close()` runs it first, so every HAL exit zeros the boards.
- **`connect`:** dual bus or `virtual=True` on `vcan0`.
- Reader fills **`joints[name]`** from **`TELEMETRY_*`** decode.

### Dual-bus send

Every **`SET_DUTY`** goes to every robot bus (`KRABBY_CAN_INTERFACES`, default `can0,can1`); boards ignore other legs’ bytes (`CAN_PROTOCOL.md`). A failed send raises `CanSendError` naming the channel; the HAL then exits, and its `close()` zeros the buses that still work.

### Isaac fullsim

**`--firmware-transport can`:** attach six sim boards on **`vcan0`**; HAL steps env; boards do not call `env.step()` themselves (`VIRTUAL_CAN.md`).

### Gamepad / model with `--stm`

Mappers pass **duty** (full stick → **1.0**, then scaled by `--stm-max-duty` in the Jetson HAL); without `--stm`, Mega serial still uses radian → PWM encoding.

### Regression

Mega path unchanged when **`KRABBY_MCU_STM`** unset. Lazy-import CAN deps only when **`stm=True`**.

## Reference

Jetson init site: `hal/server/jetson/hal_server.py`. Isaac transport: `hal/server/isaac/command_backend_cli.py`.