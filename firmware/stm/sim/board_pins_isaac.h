#pragma once

#include <stddef.h>
#include <stdint.h>

#include "board.h"
#include "board_pins.h"

void krabby_sim_set_tick_ms(int ms);
void krabby_sim_set_pot(leg_t *leg, int motor, uint16_t raw);
void krabby_sim_set_hall(leg_t *leg, int motor, int32_t count);
float krabby_sim_get_duty(leg_t *leg, int motor);
void krabby_sim_set_fault(leg_t *leg, int motor, int fault);
/* 1 when the motor's zero-duty policy is brake, 0 when Hi-Z. */
int krabby_sim_get_safe_brake(leg_t *leg, int motor);
void krabby_sim_set_current_ma(leg_t *leg, int motor, uint16_t ma);
/* KRABBY_BOARD_ERROR_* flags the board reports (ADC/encoder or PWM start failures). */
void krabby_sim_set_board_errors(leg_t *leg, uint8_t flags);
/* Configuration page fixtures: load before app_init, read back after SAVE. */
int krabby_sim_config_page_load(board_pins_t *pins, const uint8_t *data, size_t size);
int krabby_sim_config_page_read(board_pins_t *pins, uint8_t *dst, size_t size);
uint32_t krabby_sim_config_write_count(board_pins_t *pins);
/* 1 when every joint was Hi-Z with zero duty at the last page write. */
int krabby_sim_config_last_write_hiz(board_pins_t *pins);

/* Resets the USB console's REBOOT_NOW requested from these pins. */
uint32_t krabby_sim_reboot_count(board_pins_t *pins);

int board_pins_isaac_slot(const board_pins_t *pins);
