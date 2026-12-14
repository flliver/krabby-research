#pragma once

/*
 * On-board stall calibration (CALIBRATE_n, plan D5). See calibration.c for the
 * phases. Every number the tests check is a named constant here, exported below.
 */

#include <stdbool.h>
#include <stdint.h>

#include "board.h"

/* Stall rule (D5): the selected feedback (config motor field 1) moved less than its threshold
 * for KRABBY_CAL_STALL_WINDOW_MS. */
/* Step-0b bench DATA (2026-12-13): the slowest measured rates at drive 20 are ~9 pot counts
 * (SLA08) and ~19 encoder counts (YH8, vref 1000) per 250 ms; the 0.6 calibration drive gives
 * ~82 encoder counts per 250 ms. */
#define KRABBY_CAL_STALL_POT_COUNTS 8
#define KRABBY_CAL_STALL_ENCODER_COUNTS 2
#define KRABBY_CAL_STALL_WINDOW_MS 250u
/* Each phase (extend, retract) aborts the calibration if it has not stalled by then. */
#define KRABBY_CAL_PHASE_TIMEOUT_MS 10000u
/* Calibration drive, logical duty (0.001 units). The force at the stops is set by the
 * configured current limit (motor field 4), which calibration never overrides. */
#define KRABBY_CAL_DRIVE_POWER 600

/*
 * Minimum span (calibration_max - calibration_min) before calibration saves. Chosen in
 * step 4; not step-0b placeholders.
 * - Pot: 10 % of the 12-bit full scale (4095). Denny's bench pots span ~2870 counts
 *   (uno-v0.3 bench/travel_limits: 490..3350 and 440..3320), so a real stroke clears it
 *   7x over, while a flat, stuck or unplugged pot, or two stalls a few stall thresholds
 *   apart, cannot.
 * - Encoder: the slowest joint seen on the robot (RR knee, ~6 counts/s under load) times
 *   one phase timeout (10 s) = 60 counts. A span below what that crawl covers in one phase
 *   is not a stroke; real strokes are >10x larger (knee 146 mm x 5.33 counts/mm ~ 780).
 */
#define KRABBY_CAL_MIN_SPAN_POT_COUNTS 410
#define KRABBY_CAL_MIN_SPAN_ENCODER_COUNTS 60

/*
 * End-of-calibration report: one unsolicited CONFIG_REPLY_n, sent whenever a calibration
 * reaches both stops. A valid SAVE request carries page 0 and field 0, so op SAVE with
 * page = joint (1..3) and field 7 (calibration_min) only ever means this report.
 *   seq 0; op 3 (SAVE); page joint_id; field 7;
 *   result: 0 OK (fields 7/8 set and saved), 7 BUSY_ARMED (fields 7/8 set in RAM but the
 *           SAVE was refused: a duty was applied; a later CONFIG SAVE persists them),
 *           4 HARDWARE (flash write or readback failed), 2 RANGE_MODE (span below the
 *           minimum, or negative: nothing written);
 *   value: measured span, extended minus retracted feedback (negative = positive duty
 *          decreased feedback: check output_reversed).
 */
#define KRABBY_CAL_REPORT_SEQ 0u

/* Exported copies so host tests read them instead of repeating numbers. */
extern const uint32_t krabby_cal_stall_pot_counts;
extern const uint32_t krabby_cal_stall_encoder_counts;
extern const uint32_t krabby_cal_stall_window_ms;
extern const uint32_t krabby_cal_phase_timeout_ms;
extern const uint32_t krabby_cal_drive_power;
extern const uint32_t krabby_cal_min_span_pot_counts;
extern const uint32_t krabby_cal_min_span_encoder_counts;

void calibration_init(leg_t *leg);
/* CALIBRATE_n for joint_id 1..3. Starts only while the SET_DUTY stream is live (see .c). */
void calibration_on_command(leg_t *leg, uint8_t joint_id);
void calibration_tick(leg_t *leg, uint32_t now_ms);

bool calibration_joint_calibrating(leg_t *leg, uint8_t joint_id);
/* True when the joint's calibration_min/max (config motor fields 7/8) differ from the defaults. */
bool calibration_joint_calibrated(leg_t *leg, uint8_t joint_id);
/* Any calibration drive running on this leg. */
bool calibration_active(leg_t *leg);

/* 0.0 at calibration_min .. 1.0 at calibration_max (selected feedback); NaN when not calibrated. */
double calibration_joint_position(leg_t *leg, uint8_t joint_id);

bool calibration_blocks_duty(leg_t *leg, int motor);
/* Safe from SysTick (the command timeout aborts calibration). */
void calibration_abort(leg_t *leg);
