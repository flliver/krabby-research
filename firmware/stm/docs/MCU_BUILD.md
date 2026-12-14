# MCU cross-build (`stm-build`)

## Purpose

Produce **`krabby_leg_app.elf`** for STM32G474 leg boards: the merged leg firmware in **`firmware/stm/{core,board,sim}`** (core safety and protocol, board drivers incl. the USB console, host sim), linked with the CubeMX project under **`firmware/stm/cubemx/`** as its linker script, startup, HAL, USB device stack and OpenBLT layout source. Denny's original bench application (`App/`) was removed; it is on `main` @ 9e0734d6 under `firmware/stm/uno-v0.3/App/`.

## What you need

| Item | Notes |
|------|--------|
| **CMake** | ≥ 3.22 (same as `firmware/Makefile`) |
| **Ninja** | on **`PATH`** (Debian/Ubuntu: `ninja-build`); `stm-build` configures with `-G Ninja` |
| **ARM GNU toolchain** | `arm-none-eabi-gcc`, `arm-none-eabi-g++`, `arm-none-eabi-objcopy` on **`PATH`**, plus newlib (the link uses `--specs=nano.specs`; Debian/Ubuntu: `libnewlib-arm-none-eabi`) |
| **Repo paths** | `firmware/stm/cubemx/` present (linker, startup, HAL sources) |
| **Generated DBC C** | `firmware/stm/dbc/generated/` — run `make -C firmware stm-dbc` if missing |

`make -C firmware stm-build` pins the **Ninja** generator. The generator decides the order of objects on the link line, so a Unix Makefiles build of the same source gives the same code at different addresses and a different `.bin`/`.srec` hash. Ninja reproduces the exported and bench-flashed images byte for byte. If `firmware/build/stm-leg` was configured earlier with another generator, delete it first. The bootloader build (`firmware/stm/bootloader/README.md`) uses Ninja too.

Reference firmware was audited with **ST GNU 14.3.1+st.2**; the merged image was built here with Ubuntu's **GCC 13.2.1** (`gcc-arm-none-eabi` + `libnewlib-arm-none-eabi`). Other recent **arm-none-eabi** GCC 12–14 builds are usually fine.

## Install toolchain

### Linux (Debian/Ubuntu)

```bash
sudo apt update
sudo apt install gcc-arm-none-eabi binutils-arm-none-eabi libnewlib-arm-none-eabi ninja-build
arm-none-eabi-gcc --version
```

Distro packages are often older; for parity with the reference audit, use the [ST STM32Cube CLT / GNU toolchain](https://www.st.com/en/development-tools/stm32cubeclt.html) and add its `bin` directory to `PATH`.

### macOS

```bash
brew install arm-none-eabi-gcc ninja
arm-none-eabi-gcc --version
```

### Windows

Install [STM32CubeCLT](https://www.st.com/en/development-tools/stm32cubeclt.html) or [xPack GNU Arm Embedded GCC](https://xpack.github.io/dev-tools/arm-none-eabi-gcc/), then ensure `arm-none-eabi-gcc` is on `PATH` in the shell you use for `make`.

## Build steps

From repo root:

```bash
make -C firmware stm-dbc          # once, or when krabby.dbc changes
make -C firmware stm-build
```

- If **`arm-none-eabi-gcc`** is on `PATH`: configures with `firmware/stm/cmake/gcc-arm-none-eabi.cmake`, links **`firmware/build/stm-leg/krabby_leg_app.elf`** using the reference OpenBLT linker script (app at `0x08003000`, `FLASH.md`).
- **Build type:** with no `CMAKE_BUILD_TYPE` the cross build defaults to **`MinSizeRel` (`-Os`)** (`firmware/stm/CMakeLists.txt`). The merged image with USB does not fit the 112 KiB app slot at `-O0`. Host builds (`host-stm`, tests) keep their own flags. Pass `-DCMAKE_BUILD_TYPE=Debug` to the CMake configure only for debugging, and expect the link to fail on size. Shared interrupt/main-loop state is `volatile` or accessed under `krabby_irq_save()` because the image is only tested at `-Os`.
- **Link checks:** the linker script asserts the OpenBLT checksum slot is at `0x080031D8` (`g_openblt_checksum`); the link fails if it moves. `--print-memory-usage` reports the flash and RAM use.
- If the toolchain is **missing**: Make prints a warning and runs a **host** smoke link only (no `.elf` for flash).

Override CubeMX tree location:

```bash
make -C firmware stm-build KRABBY_HW_FIRMWARE=/path/to/Firmware
```

## Verify

```bash
file firmware/build/stm-leg/krabby_leg_app.elf    # expects ARM, EABI5
arm-none-eabi-size firmware/build/stm-leg/krabby_leg_app.elf
```

Current merged image at `-Os` with the USB console: **FLASH 52,804 B** of the 112 KiB (114,688 B) app slot (35,324 B without USB at the step-6 build). The v03merge size gate was 102,400 B.

## Reference

| Topic | Path |
|--------|------|
| OpenBLT / flash layout | [FLASH.md](./FLASH.md), `firmware/stm/bootloader/README.md` |
| Bootloader build; v0.3 bring-up history | `firmware/stm/bootloader/README.md`; `firmware/stm/docs/history/UNO_V03_README.md` |
| Board port (files, hardware glue) | `firmware/stm/board/README.md` |
| Sim twin | `firmware/stm/sim/README.md` |