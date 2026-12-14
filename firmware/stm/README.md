# Leg controller firmware (STM32)

MCU application, host Python, and **`krabby.dbc`** for six leg boards. The leg firmware here merges two earlier ones: the `krabby.dbc` protocol and sim twin (this tree) plus the drivers and safety features first bench-tested in `uno-v0.3/` (command timeout, travel limits, polarity, DAC current limit, flash config, OpenBLT, USB console).

## Specifications

[`docs/README.md`](docs/README.md) · [`docs/MCU_BUILD.md`](docs/MCU_BUILD.md) · [`dbc/krabby.dbc`](dbc/krabby.dbc)

## Layout

| Path | Role |
|------|------|
| `core/` | Hardware-independent firmware, built for the MCU and the host sim/tests: `can_handler`, `telemetry_handler` (`TELEMETRY`, `STATUS`), `safety` (command timeout, limits, polarity, latches, USB owner), `config` (schema 4, flash image codec), `calibration`, `usb_console` |
| `board/` | STM32G474 hardware: `board_pins_stm32` (drivers, DAC, ADC, flash config page), `can_stm32` (FDCAN2, XCP re-entry), `usb_cdc_stm32`, `stm32g4xx_it`, `main` |
| `sim/` | `board_pins_isaac` (incl. an in-memory config page), `can_sim` (host twin of `board/`) |
| `cli/` | `krabby-firmware-stm` |
| `codec.py`, `ids.py`, `can_transport.py` | Host CAN stack |
| `dbc/` | `krabby.dbc`, `generated/`, `make stm-dbc` |
| `cubemx/` | Denny's CubeMX project (`.ioc`, HAL/CMSIS drivers, USB middleware, `Inc/`, `Src/`, startup, OpenBLT-layout linker script), linked by the merged build |
| `bootloader/` | OpenBLT bootloader sources, its own linker script and toolchain file; `first-load/` = blank-board USB DFU image and steps |
| `vendor/openblt/` | OpenBLT host tools and docs (target sources are not committed) |
| `tools/` | Denny's GUIs and bench tools (`krabby.py`, `openblt_canable.py`, `check_artifacts.py`, …) |
| `bench/` | Denny's bench records and images (read by the unit tests) |
| `docs/` | Protocol, flash, build and hardware docs; `APPLICATION_PROTOCOL.md` + `config_schema.json` (USB protocol); `history/` = the v0.3 bring-up README, development log and audit |

## Build

```bash
make -C firmware stm-dbc
make -C firmware stm-build       # MCU leg app, -Os (MinSizeRel) by default; links with firmware/stm/cubemx (KRABBY_HW_FIRMWARE)
make -C firmware host-stm        # libkrabby_stm_host for sim/tests
```

The merged app links at `0x08003000` (OpenBLT at `0x08000000`, config page at `0x0801F000`; `docs/FLASH.md`). Cross-build pulls linker, startup, and HAL from **`firmware/stm/cubemx/`** by default. If that CubeMX tree moves, set **`KRABBY_HW_FIRMWARE`** and update `firmware/stm/CMakeLists.txt`, `firmware/stm/cmake/gcc-arm-none-eabi.cmake`, `cubemx_from_hw.cmake`, and `firmware/Makefile` `stm-build`.

Comments in `core/`, `board/` and the tests that cite `uno-v0.3/...` (for example `uno-v0.3/App/Src/app_service.c`) refer to Denny's original tree as it is on `main` @ 9e0734d6; that tree now lives here as `cubemx/`, `bootloader/`, `tools/`, `bench/` and `docs/`, and its `App/` was removed.

## Host

```bash
pip install -e "firmware[stm]"
pytest tests/unit/firmware/stm/
```