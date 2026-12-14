# OpenBLT (bootloader)

OpenBLT bootloader sources (`main.c`, `hooks.c`, `can.c`, `blt_conf.h`, `flash_layout.c`), its own linker script (`STM32G474xx_FLASH.ld`, bootloader region `0x08000000`–`0x08002FFF`) and its own toolchain file (`gcc-arm-none-eabi.cmake`). The shipped memory map and CAN programming flow live in [`../docs/FLASH.md`](../docs/FLASH.md). `first-load/` holds the blank-board USB DFU image and steps.

Build (from `firmware/stm/`, once the OpenBLT target sources are present under `vendor/openblt/Target/Source`; they are not committed):

```bash
cmake -S bootloader -B build/bootloader -G Ninja -DCMAKE_TOOLCHAIN_FILE=$PWD/bootloader/gcc-arm-none-eabi.cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/bootloader
```

Never use `firmware/stm/cmake/gcc-arm-none-eabi.cmake` for the bootloader: it forces the application linker script (`0x08003000`), and the link succeeds silently.

**Linker regions** for the leg MCU build (`../cubemx/STM32G474xx_FLASH.ld`) must match this bootloader's layout. Do not move the application base (`0x08003000`) or config page (`0x0801F000`, 4 KiB) without updating both linker scripts and `FLASH.md`.
