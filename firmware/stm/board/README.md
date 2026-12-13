# MCU board port (`board/`)

STM32G474 leg controller: pin HAL, FDCAN2, USB CDC, fault handlers, and `main.c` entry. Drive safety (command timeout, limits, polarity, latches, SAVE rule) lives in `../core/`; this layer is the hardware side of `board_pins_t`.

| File | Role |
|------|------|
| `stm32_bringup.c` | VTOR, `HAL_Init`, clocks, `stm32_cubemx_periph_init`, `MX_FDCAN2` |
| `stm32_cubemx_init.c` | CubeMX GPIO/ADC/TIM/I2C (from `firmware/stm/uno-v0.3/Src/main.c`) |
| `board_pins_stm32.h` | `board_pins_stm32_poll()` from `main` loop; `board_stm32_node_switch()`, `board_stm32_emergency_sleep()` |
| `hw_handles.h` | `hfdcan2`, app flash base |
| `can_stm32.c` | FDCAN start, IRQ RX queue, `can_send` / `can_receive`; XCP `CONNECT` re-entry (`0x667 + node switch`, 2 bytes, first `0xFF`: drivers asleep, then reset into OpenBLT) |
| `usb_cdc_stm32.c` / `.h` | USB CDC class callbacks, RX ring (volatile, ARM generation stamped per byte), main-loop poll feeding `core/usb_console.c`; the USB device stack itself is Denny's, compiled from `uno-v0.3/` |
| `stm32g4xx_it.c` | ISRs (replaces `uno-v0.3/Src/stm32g4xx_it.c`): every fault handler and NMI put all drivers to sleep (`board_stm32_emergency_sleep`), except an NMI for a flash double-ECC error inside the config page, which returns so the boot read falls back to defaults; SysTick runs the core command timeout; FDCAN2 and USB IRQs |
| `board_pins_stm32.c` | `board_pins_t` for DRV8262 (brake / Hi-Z, wake sequencing, qualified nFAULT, sticky fault-seen bit), DAC7574 current limit with I2C readback, ADC + per-channel IIR filter (pot = `filtered[5+m]`, IPROPI mA), encoders, node switch (PC13 = bit 2, PB4 = bit 1, PB5 = bit 0; 0 and 7 reach core as unprovisioned), config page read/write at `0x0801F000` (refuses DBANK=1) |
| `main.c` | `stm32_hw_init()` → `app_init` → `app_tick` loop |

Each hardware function in `board_pins_stm32.c` names the `uno-v0.3/App/Src/app_service.c` lines it was ported from. The HAL, USB middleware, linker script and startup come from `firmware/stm/uno-v0.3/` (`../cmake/cubemx_from_hw.cmake`).

**Build:** `make -C firmware stm-build` — toolchain install: [`../docs/MCU_BUILD.md`](../docs/MCU_BUILD.md)

- With **`arm-none-eabi-gcc`** on `PATH`: cross-builds **`krabby_leg_app.elf`** using the reference **OpenBLT** linker script (`STM32G474xx_FLASH.ld`), CubeMX startup, and HAL and USB device objects from `firmware/stm/uno-v0.3/` (override **`KRABBY_HW_FIRMWARE`** if that tree relocates; sync `firmware/stm/cmake/` + Makefile).
- MCU builds default to **`-Os`** (MinSizeRel); the merged image with USB is 52,804 B of the 112 KiB app slot (`../docs/FLASH.md`).
- Without the toolchain: host compile only (smoke link for CI); no `.elf`.