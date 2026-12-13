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
 *     held awake in brake stops every motor (Hi-Z); node-invalid (switch 0 or 7 never drives).
 *   - board errors (KRABBY_BOARD_ERROR_*: ADC/encoder or PWM start) keep every motor off,
 *     Hi-Z, while the board reports them (STATUS SENSOR_ERROR / READY 0).
 *
 * Time: one core clock per leg, the now_ms that app_tick() receives (main.c passes
 * HAL_GetTick(); the host sim passes its sim clock, the same value it gives
 * krabby_sim_set_tick_ms). app_tick() publishes it with safety_set_clock() before it
 * drains RX, so a SET_DUTY is stamped with the tick that processed it. Never wall time.
 *
 * Interrupt safety: safety_check_timeout() may run from SysTick. All state it
 * touches is volatile, and the main-loop paths that evaluate and write motor
 * outputs run inside krabby_irq_save()/restore() (Denny's race guard).
 */

#include <stdbool.h>
#include <stdint.h>

#include "board.h"

/* Stuck-pot latch (D4): an extend duty applied this long while the filtered pot stays
 * at or below the threshold stops the motor and latches POT_STUCK. */
#define KRABBY_POT_STUCK_THRESHOLD_COUNTS 8u /* PLACEHOLDER: set from step-0b DATA */
#define KRABBY_POT_STUCK_TIME_MS 1000u       /* PLACEHOLDER: set from step-0b DATA */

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

/* Exported copies of the placeholders so host tests read them instead of repeating numbers. */
extern const uint32_t krabby_pot_stuck_threshold_counts;
extern const uint32_t krabby_pot_stuck_time_ms;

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
/* Config write / SAVE / LOAD: commands 0, every motor Hi-Z until the next SET_DUTY. */
void safety_disarm(leg_t *leg);
/* After a config apply: clears POT_STUCK and the fault latch; hardware_ok false = DAC failure. */
void safety_on_config_applied(leg_t *leg, bool hardware_ok);
/* SAVE rule (D5): every applied duty 0 and no calibration drive running. */
bool safety_save_allowed(leg_t *leg);

bool safety_node_invalid(leg_t *leg);
/* A valid SET_DUTY arrived within watchdog_timeout and no timeout or disarm since. */
bool safety_cmd_live(leg_t *leg);
bool safety_cmd_timeout(leg_t *leg);
bool safety_fault_latched(leg_t *leg);
bool safety_hw_error(leg_t *leg);
bool safety_pot_stuck(leg_t *leg, int motor);
int16_t safety_applied(leg_t *leg, int motor);
uint8_t safety_motor_flags(leg_t *leg, int motor);
/* Selected feedback (config motor field 1): pot counts or encoder counts. */
int32_t safety_feedback(leg_t *leg, int motor);
