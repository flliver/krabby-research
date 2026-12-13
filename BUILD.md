# v03merge leg-board app image (STM32G474RB, uno-v0.3 board)

- Source: feat/v03-merged-fw @ 17be4684 (step-0b bench constants; Isaac CAN e2e 7/7, socketcan 1/1, unit pass).
- Build: arm-none-eabi-gcc 13.2.1, CMake MinSizeRel (-Os), USB console on, KRABBY_HW_FIRMWARE=firmware/stm/uno-v0.3.
- Size: text 52,536 + data 508 = 53,080 B flash (app partition 112 KiB at 0x08003000; gate 102,400 B).
- Layout: .isr_vector at 0x08003000; g_openblt_checksum at 0x080031D8 (linker ASSERT passes).
- The .srec carries the startup placeholder 0x55AA11EE at 0x080031D8; the OpenBLT loader writes the
  signature when it finalizes the download. Post-flash readback at 0x080031D8 must be 0xAFFA197A
  (two's complement of the sum of the first seven vector words of this image).
- Bench constants (core/safety.h, core/calibration.h, core/config.h): POT_STUCK threshold 0 counts,
  stuck time 1000 ms, calibration stall pot 8 / encoder 2 counts per 250 ms, compiled vref default
  100 mV (set M2's YH8 to 1000 mV per board with SET + SAVE).
- BOARD_INFO commit field reads 0 (core/version.h is synced only by the CI publish step); identify
  this image by the SHA-256 below.
- Option bytes must be DBANK=0 (config page 31 at 0x0801F000).
5762a11754bfbaf1c5c216a8aec7496f3662bf4366503cc90070cae0717b64a8  krabby_leg_app.elf
cf01771e136a99c7cafaa62ea71952103311aa68c30fb8a1732ec47c74460a23  krabby_leg_app.srec
