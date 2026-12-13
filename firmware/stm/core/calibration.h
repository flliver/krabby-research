#pragma once

#include <stdbool.h>
#include <stdint.h>

#include "board.h"

/* Calibration stall thresholds (plan D5; the stall window is 250 ms). Step 3 still detects the
 * stall on the encoder only; the pot threshold is used once step 4 reworks the detector. */
#define KRABBY_CAL_STALL_POT_COUNTS 8     /* PLACEHOLDER: set from step-0b DATA */
#define KRABBY_CAL_STALL_ENCODER_COUNTS 2 /* PLACEHOLDER: set from step-0b DATA */

void calibration_init(leg_t *leg);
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
