# Flash over CAN (OpenBLT)

Leg-board programming uses **OpenBLT** on CAN-FD (see `firmware/stm/bootloader/` for the shipped bootloader and its layout). Flash traffic is **not** defined in **`krabby.dbc`**; host **`krabby-firmware --stm update`** is not implemented yet.

## Purpose

In-field programming of leg-board **application** firmware over CAN-FD using **OpenBLT** on the board. Fleet **`update`** from Krabby CLI is future work (`HOST_INTEGRATION.md`).

## Components

- **Bootloader:** **OpenBLT** on **STM32G474**, CAN-FD transport + **XCP** programming protocol
- **Artifacts:** **`leg_app.elf`**, **`leg_bootloader.elf`** on S3 (`krabby-firmware-public`)
- **Host:** `firmware/stm/flash.py`, invoked from CLI **`update`**
- **Preserved NV:** the config page (schema 4: watchdog, safe state, travel limits, polarity, joint calibration endpoints; `LEG_BOARD_CONTROL.md`). Leg identity is the node switch, not NV (`PROVISIONING.md`)

## Critical points

- **Scope:** normal **`update`** flashes **application** only. **`leg_bootloader.elf`** is for factory/recovery (separate CLI flag **`--bootloader`**, manufacturing use); not run on every fleet OTA.
- **Dual artifact CI:** each release branch build publishes **`leg_app.elf`**, **`leg_bootloader.elf`**, **`leg_app_sha256`**, **`leg_boot_elf_sha256`** via `firmware/manifest.py` and `publish-firmware.yml`.
- **Memory model (the linker script `firmware/stm/cubemx/STM32G474xx_FLASH.ld` is the single source; the merged app links against it unchanged):**

| Region | Flash start | Size | Erased on app OTA |
|--------|-------------|------|-------------------|
| Bootloader (OpenBLT) | `0x08000000` | **12 KiB** (`0x08000000`–`0x08002FFF`), write-protected | **Never** by `update` |
| Application image | `0x08003000` | **112 KiB** (`0x08003000`–`0x0801EFFF`) | Yes (full app slot) |
| Config page | `0x0801F000` | **4 KiB** (`0x0801F000`–`0x0801FFFF`, flash page 31) | **Never** by `update` |

Application link base **`0x08003000`**. Flash is **DBANK=0** (single 128 KiB bank, 4 KiB pages); with DBANK=1 page 31 is not this page, so the firmware refuses to write the config page if the option bit is set. The config page holds Denny's **schema 4** image: a 16-byte header (magic `0x4B524346`, schema, size, CRC32) then the 224-byte dataset (4 pages x 14 `int32` fields; field table in `LEG_BOARD_CONTROL.md`). Images of **schema 2 and 3** (four 12-field pages) decode and migrate in RAM on read, without touching flash; a page with no magic, a bad CRC or an invalid dataset falls back to defaults (STATUS `NO_CONFIG`). The calibration endpoints (`calibration_min` / `calibration_max`, motor fields 7/8) live in this image. The old separate calibration record on page 31 (Bruce's firmware) no longer exists. Bootloader update reprograms **`0x08000000`–`0x08002FFF`** only via **`--bootloader`**.

- **OpenBLT validity marker:** OpenBLT starts the app only if the checksum slot at **`0x080031D8`** (app base + `0x1D8`, the vector-table signature word `g_openblt_checksum` in `cubemx/startup_stm32g474xx.s`) matches the vector table. The linker script has `ASSERT(g_openblt_checksum == 0x080031D8, ...)`, so a build fails if the slot moves. The linked `.elf` carries a placeholder (`0x55AA11EE`) there; the programming tools (`tools/openblt_canable.py`, `package_load_me_first.py`) write the real value, the two's complement of the sum of the first seven vector words.
- **Build type and size:** MCU builds default to **MinSizeRel (`-Os`)** (`firmware/stm/CMakeLists.txt`, set whenever the cross build gets no `CMAKE_BUILD_TYPE`). At `-O0` the merged image with USB (about 117 KB projected) would not fit the 112 KiB slot. Current merged image with the USB console: **FLASH 52,804 B** (of 114,688 B in the slot; the v03merge gate was 102,400 B). Without USB it was 35,324 B at the step-6 build.
- **Boot entry (application running):** the XCP re-entry, as in OpenBLT's demo application (`board/can_stm32.c` RX interrupt, the same test as `uno-v0.3/App/Src/can_bridge.c`).
  1. Host sends the XCP CONNECT frame for **one** leg: standard ID **`0x667` + node switch**, classic DLC **2**, first byte **`0xFF`**.
  2. The application puts every driver to sleep (emergency sleep) and calls `NVIC_SystemReset`. It sends no reply or acknowledgement of its own.
  3. After the reset OpenBLT runs and holds its **2 s backdoor window** (`BOOT_BACKDOOR_ENTRY_TIMEOUT_MS 2000`, backdoor hooks off, `bootloader/blt_conf.h`). The host repeats CONNECT until OpenBLT answers on **`0x7E1` + node switch**; then the node stays in the bootloader for the session.
- **Boot entry (cold power or any reset):** OpenBLT stays in the bootloader when the application vector table fails the checksum at `0x080031D8`. There is no backup-register or other "enter bootloader" flag. Otherwise it opens the same 2 s backdoor window and starts the application only if no XCP CONNECT arrived. That window runs on **every** reset (power-on, REBOOT_NOW, XCP re-entry, fault reset), so the application, and its CAN traffic, starts about 2 s after the reset.
- **Boot exit (success):** OpenBLT validates the programmed app (checksum slot above), clears session latch, jumps to **`0x08003000`**; application runs and **`BOARD_INFO_*`** reflects the new build when telemetry is up.
- **Boot exit (abort):** host aborts the session; OpenBLT stays running; operator may retry **`update`** without power cycle.

### Host `krabby-firmware --stm update`

Operator contract matches **`HOST_INTEGRATION.md`**; wire steps:

1. Resolve S3 build → cache **`~/.cache/krabby-firmware/<branch>/<commit>/leg_app.elf`**.
2. Verify SHA against manifest before any CAN traffic.
3. **Target set:** default **six** provisioned legs; **`--leg <code>`** restricts to one (`FL`, `FR`, `ML`, `MR`, `RL`, `RR`).
4. Per leg (parallel per bus, max three concurrent on `can0`, three on `can1`):
   - Start OpenBLT session → confirm **bootloader** mode.
   - Stream **`.elf`** loadable segments through **XCP** (OpenBLT CAN driver).
   - **Verify** (OpenBLT post-program check).
   - Commit session → confirm **application** mode and expected version/SHA (e.g. **`BOARD_INFO_*`**, CLI).
5. Exit **0** only when every targeted leg reports success; print per-leg progress lines.

**Bootloader recovery:** `krabby-firmware --stm update --bootloader --leg <code>` uses **`leg_bootloader.elf`** and the same session machinery; **one leg at a time** only; operator confirmation required in CLI (manufacturing).

### Power loss mid-update

| State after power returns | Expected behavior |
|---------------------------|-------------------|
| OpenBLT running, app slot incomplete | Node stays in **bootloader**; re-run **same** `krabby-firmware --stm update` (same branch/commit); OpenBLT resumes programming (erase/program from last completed sector per OpenBLT log). |
| OpenBLT running, transfer idle | Same — retry **`update`**. |
| Valid app + incomplete session flag | Application runs; retry **`update`** starts a new session. |
| Config page | Unchanged — limits and cal endpoints remain (`CONFIG GET`, telemetry confirm). |

**Power loss during update:** cut power mid-flash, restore power, run **`update`** again until complete — no manual JTAG.

### OpenBLT configuration (firmware)

- **Transport:** CAN-FD, same bit timing as application (`CAN_PROTOCOL.md`).
- **Connection:** logical **point-to-point** per leg index (host addresses one node even on daisy chain).
- **Clock / MCU:** **STM32G474**; OpenBLT port uses on-chip flash driver; vector table offset for app **`0x3000`** (`0x08003000`).
- **Watchdog:** none. Neither OpenBLT (COP hooks off) nor the merged application enables the independent watchdog (IWDG); the application's command timeout (`LEG_BOARD_CONTROL.md`) is a software timer, not a hardware watchdog.

### Bench checklist (flash and config)

- **Option bytes: DBANK=0** (single bank, 4 KiB pages). The config write refuses DBANK=1, but the boot-time config read at `0x0801F000` is not guarded, so with DBANK=1 the board would read part of the application as its config (a bad CRC then falls back to defaults). Check DBANK before the first boot of a new board.
- Power lost during a config SAVE (about 25 to 45 ms of erase and program) can leave a doubleword with a double ECC error in page 31. The NMI handler recognises an ECC error inside the config page and returns, so the board boots on defaults with `NO_CONFIG`; write the config again.

### Regions that must survive application `update`

| Data | Location | Verified after OTA |
|------|----------|---------------------|
| Config page (schema 4: limits, polarity, safe state, watchdog, `calibration_min` / `calibration_max`) | `0x0801F000` | `CONFIG GET` over CAN / USB; telemetry `position` |
| OpenBLT bootloader | `0x08000000` | unchanged unless `--bootloader` |

Host **`update`** must not send **`ProvisionSet`**; leg identity is the node switch (`PROVISIONING.md`).

## Reference

### S3 keys (per branch build)

| File | Upload path pattern |
|------|---------------------|
| `leg_app.elf` | `{branch}/builds/{build_key}/leg_app.elf` |
| `leg_bootloader.elf` | `{branch}/builds/{build_key}/leg_bootloader.elf` |

### Host `image_kind` (CLI)

| Value | ELF used |
|-------|----------|
| 0 | `leg_app.elf` |
| 1 | `leg_bootloader.elf` |

### Error codes (host / OpenBLT session)

| Code | Meaning |
|------|---------|
| 0 | OK |
| 1 | CRC mismatch |
| 2 | Erase failed |
| 3 | Program failed |
| 4 | Verify failed |
| 5 | Wrong leg index / busy |
| 6 | NV protect violation |

### Implementation ownership

| Piece | Location |
|-------|----------|
| OpenBLT + linker memory map | `firmware/stm/bootloader/` (bootloader + its linker script), `firmware/stm/cubemx/STM32G474xx_FLASH.ld` (app); merged app in `firmware/stm/{core,board,sim}` |
| `flash.py` + CLI `update` | `firmware/stm/flash.py`, `cli_stm.py` |
| CI publish `.elf` | `firmware/manifest.py`, `publish-firmware.yml` |

Change this doc when the memory map or OpenBLT transport contract changes.