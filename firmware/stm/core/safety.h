#pragma once

/*
 * Hardware-independent drive safety (plan D2, D4, D8), ported from uno-v0.3
 * App/Src/app_service.c (App_Tick, motor_poll, motor_status) into core/ so the
 * sim twin and host tests run it:
 *   - command timeout: no valid SET_DUTY for watchdog_timeout x 10 ms -> every
 *     duty 0, each motor to its configured safe state, CMD_TIMEOUT; the next
 *     SET_DUTY clears it and drives. Boot stays off until the first SET_DUTY.
 *   - travel limits (native or normalized units) checked on the logical duty,
 *     then output_reversed applied to the electrical PH direction.
 *   - pot-0 rule and the stuck-pot latch (POT_STUCK).
 *   - fault latch (FAULT_LATCHED): a driver fault on a driving motor or on an idle motor
 *     held awake in brake stops every motor (Hi-Z). The latch is sticky: no SET_DUTY clears
 *     it (zero-duty keep-alives included); only reset or a config write (SET, DEFAULTS,
 *     LOAD; not SAVE or GET) does, in safety_on_config_applied. The write leaves every
 *     driver asleep (the DRV8262 fault reset); a driver fault that persists re-latches on
 *     the next drive. Node-invalid: switch 0 or 7 never drives.
 *   - board errors (KRABBY_BOARD_ERROR_*: ADC/encoder or PWM start) keep every motor off,
 *     Hi-Z (STATUS SENSOR_ERROR / READY 0). The sensor error latches like the fault latch:
 *     it holds after the board stops reporting it, until reset or a config write (SET,
 *     DEFAULTS, LOAD) in safety_on_config_applied. (The board keeps its output error itself.)
 *
 * Time: one core clock per leg, the now_ms that app_tick() receives (main.c passes
 * HAL_GetTick(); the host sim passes its sim clock, the same value it gives
 * krabby_sim_set_tick_ms). app_tick() publishes it with safety_set_clock() before it
 * drains RX, so a SET_DUTY is stamped with the tick that processed it. Never wall time.
 *
 * USB drive owner (plan D6), ported from uno-v0.3 App_Request ARM/DISARM/MOTOR and App_Tick:
 *   - a USB MOTOR command needs a USB ARM; ARM and MOTOR are refused (BUSY) while a
 *     SET_DUTY has arrived in the last KRABBY_USB_CAN_HOLDOFF_MS; any SET_DUTY disarms USB.
 *   - one owner at a time: USB ARM ends the CAN stream's ownership (no CMD_TIMEOUT, so the
 *     CAN command timeout has nothing left to stop), and a SET_DUTY ends USB's.
 *   - USB's own watchdog: Denny's, node field 1 (watchdog_timeout x 10 ms) from ARM or the
 *     last accepted MOTOR, checked in SysTick; it disarms USB and needs an explicit re-ARM.
 *   - a USB command is a command[] like a SET_DUTY slice, so it goes through the same
 *     limits, polarity, pot-0/stuck-pot, fault latch, board-error and node-invalid inhibits.
 *   - USB ARM is refused while the fault latch is set (only reset or a config write clears
 *     it, see above). A latching fault disarms USB.
 *
 * Interrupt safety: safety_check_timeout() may run from SysTick. All state it
 * touches is volatile, and the main-loop paths that evaluate and write motor
 * outputs run inside krabby_irq_save()/restore() (Denny's race guard). The USB
 * epoch is read from the USB RX interrupt (safety_usb_epoch).
 */

#include <stdbool.h>
#include <stdint.h>

#include "board.h"

/* Stuck-pot latch (D4): an extend duty applied this long while the filtered pot stays
 * at or below the threshold stops the motor and latches POT_STUCK. */
/* Step-0b bench DATA (2026-12-13, SLA08 at vref 1000): the unplugged pot holds at exactly 0
 * (threshold 0; a healthy SLA08 rests at 2 at full retract); lift at the lowest jog duty is
 * <= 0.5 s, so 2x lift is under the 1 s floor. */
#define KRABBY_POT_STUCK_THRESHOLD_COUNTS 0u
#define KRABBY_POT_STUCK_TIME_MS 1000u

/* A pot reading at or above this is invalid (railed / disconnected). */
#define KRABBY_POT_INVALID_COUNTS 4095u
/* SET_DUTY raw units: 0.001 duty per count, |raw| <= 1000. */
#define KRABBY_DUTY_FULL_SCALE 1000

/* Per-motor STATUS flag bits (krabby.dbc STATUS_n bytes 5..7). */
#define KRABBY_MOTOR_FLAG_ACTIVE 0x01u
#define KRABBY_MOTOR_FLAG_LOWER 0x02u
#define KRABBY_MOTOR_FLAG_UPPER 0x04u
#define KRABBY_MOTOR_FLAG_INHIBITED 0x08u
#define KRABBY_MOTOR_FLAG_DRIVER_FAULT 0x10u
#define KRABBY_MOTOR_FLAG_POT_STUCK 0x20u

/* D6: a USB ARM or MOTOR is refused while a SET_DUTY arrived less than this long ago. */
#define KRABBY_USB_CAN_HOLDOFF_MS 1000u

/* Exported copies of the bench constants so host tests read them instead of repeating numbers. */
extern const uint32_t krabby_pot_stuck_threshold_counts;
extern const uint32_t krabby_pot_stuck_time_ms;
extern const uint32_t krabby_usb_can_holdoff_ms;

void safety_init(leg_t *leg);
/* Publish the core clock for this tick (app_tick does this first). */
void safety_set_clock(leg_t *leg, uint32_t now_ms);
uint32_t safety_clock(leg_t *leg);
/* A valid SET_DUTY for this leg (raw duty per joint, logical sign). */
void safety_on_set_duty(leg_t *leg, const int16_t duty[3], uint32_t now_ms);
/* Command timeout only; safe from SysTick. Returns true when it fired. */
bool safety_check_timeout(leg_t *leg, uint32_t now_ms);
/* Main loop: timeout, fault latch, stuck-pot, then re-apply every motor (limits are live). */
void safety_tick(leg_t *leg, uint32_t now_ms);
/* Calibration drive request (logical, -1000..1000); 0 ends it. Ignores travel limits (D5). */
void safety_set_calibration_drive(leg_t *leg, int motor, int power);
/* Config write / SAVE / LOAD / reboot: commands 0, USB disarmed, every motor Hi-Z until the
 * next SET_DUTY (or USB ARM + MOTOR). */
void safety_disarm(leg_t *leg);
/* After a config apply (reset included): clears POT_STUCK, the fault latch and the sensor-error
 * latch (the only place the latches clear) and each motor's board fault-seen record (clear_fault); every driver is
 * asleep after the caller's disarm. hardware_ok false = DAC failure. */
void safety_on_config_applied(leg_t *leg, bool hardware_ok);
/* SAVE rule (D5): every applied duty 0 and no calibration drive running. */
bool safety_save_allowed(leg_t *leg);

bool safety_node_invalid(leg_t *leg);
/* A valid SET_DUTY arrived within watchdog_timeout and no timeout or disarm since. */
bool safety_cmd_live(leg_t *leg);
/* Every command in this leg's current slice (SET_DUTY or USB MOTOR) is 0. */
bool safety_commands_zero(leg_t *leg);
/* USB REBOOT_NOW accepted: every motor off and Hi-Z, and nothing (SET_DUTY or USB) drives
 * again until the reset (safety_init). */
void safety_inhibit_all(leg_t *leg);
bool safety_cmd_timeout(leg_t *leg);
bool safety_fault_latched(leg_t *leg);
bool safety_hw_error(leg_t *leg);
/* read_board_errors with the sensor error latched (see above); STATUS and USB report this. */
uint8_t safety_board_errors(leg_t *leg);
bool safety_pot_stuck(leg_t *leg, int motor);
int16_t safety_applied(leg_t *leg, int motor);
uint8_t safety_motor_flags(leg_t *leg, int motor);
/* Selected feedback (config motor field 1): pot counts or encoder counts. */
int32_t safety_feedback(leg_t *leg, int motor);
/* Last command of the current owner (CAN slice or USB MOTOR), logical, raw; 0 when none. */
int16_t safety_command(leg_t *leg, int motor);

/* ---- USB drive owner (D6). Results are LEG_CONFIG_RESULT_* codes. ---- */
/* USB ARM: OK, BUSY (SET_DUTY within the hold-off), HARDWARE (node invalid, fault latch,
 * DAC or board error). Clears the USB timeout, starts its watchdog, outputs stay Hi-Z. */
unsigned safety_usb_arm(leg_t *leg, uint32_t now_ms);
/* USB MOTOR (logical, -1000..1000): OK, DISARMED (not armed, or `stale`: the request
 * started before the current ARM generation), BUSY (SET_DUTY within the hold-off). */
unsigned safety_usb_motor(leg_t *leg, const int16_t duty[3], bool stale, uint32_t now_ms);
/* USB DISARM: ends USB ownership (configured safe state). A CAN-owned drive is untouched. */
void safety_usb_disarm(leg_t *leg);
bool safety_usb_armed(leg_t *leg);
/* Set when the USB watchdog disarmed USB; cleared only by a USB ARM (Denny's timed_out). */
bool safety_usb_timed_out(leg_t *leg);
/* ARM generation; changes on every USB arm, disarm, timeout and SET_DUTY takeover.
 * Safe from the USB RX interrupt. */
uint32_t safety_usb_epoch(leg_t *leg);
