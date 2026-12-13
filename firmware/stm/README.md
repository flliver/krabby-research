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
| `bootloader/` | OpenBLT layout notes (the bootloader itself, `Bootloader/`, lives in `uno-v0.3/`; preserve linker regions) |
| `uno-v0.3/` | Denny's bring-up project: CubeMX/HAL/USB middleware/linker/startup (linked by the merged build), the OpenBLT bootloader, the GUIs and tools, and `App/` as the frozen bench reference image (not built by `stm-build`) |

## Build

```bash
make -C firmware stm-dbc
make -C firmware stm-build       # MCU leg app, -Os (MinSizeRel) by default; links with firmware/stm/uno-v0.3 (KRABBY_HW_FIRMWARE)
make -C firmware host-stm        # libkrabby_stm_host for sim/tests
```

The merged app links at `0x08003000` (OpenBLT at `0x08000000`, config page at `0x0801F000`; `docs/FLASH.md`). Cross-build pulls linker, startup, and HAL from **`firmware/stm/uno-v0.3/`** by default. If that CubeMX tree moves, set **`KRABBY_HW_FIRMWARE`** and update `firmware/stm/cmake/gcc-arm-none-eabi.cmake`, `cubemx_from_hw.cmake`, and `firmware/Makefile` `stm-build`.

## Host

```bash
pip install -e "firmware[stm]"
pytest tests/unit/firmware/stm/
```