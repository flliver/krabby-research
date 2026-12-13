#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "board_pins.h"

/**
 * Per-leg runtime state. Firmware uses one instance; the host sim creates six.
 * leg_index 0–5 maps to leg_id 1–6 (node switch order). A node switch of 0 or 7
 * is unprovisioned: leg_index = KRABBY_LEG_INDEX_UNASSIGNED (6), no leg slice.
 */
typedef struct leg {
    uint8_t leg_index;
    uint8_t joint_count;
    board_pins_t *pins;
} leg_t;

/* motor / joint_index 0 = hip_yaw, 1 = hip_pitch, 2 = knee (wire joint_id = index + 1). */
void send_pwm(leg_t *leg, int motor, bool direction, int power_0_to_1000);
void set_safe_state(leg_t *leg, int motor, bool brake);
float read_applied_duty(leg_t *leg, int motor);
uint16_t read_pot(leg_t *leg, int motor);
int32_t read_hall(leg_t *leg, int motor);
bool read_fault(leg_t *leg, int motor);
void clear_fault(leg_t *leg, int motor);
bool config_page_read(leg_t *leg, uint8_t *dst, size_t size);
bool config_page_write(leg_t *leg, const uint8_t *src, size_t size);
bool set_current_limit(leg_t *leg, int motor, int32_t vref_mv, uint16_t *dac_code);
uint16_t read_current_ma(leg_t *leg, int motor);
void emergency_stop(leg_t *leg);
uint8_t read_board_errors(leg_t *leg);
uint32_t leg_now_ms(leg_t *leg);
/* Raw node switch 0..7 (0 when the board has no node_id hook). */
uint8_t read_node_switch(leg_t *leg);
bool read_adc_snapshot(leg_t *leg, board_adc_snapshot_t *out);
bool read_uid(leg_t *leg, uint32_t uid[3]);
void board_reboot(leg_t *leg);
