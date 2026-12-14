#pragma once

#include <stdint.h>

#include "board.h"

/* Main loop, after app_tick: ADC/encoder sampling (1 kHz) and motor sequencing. */
void board_pins_stm32_poll(leg_t *leg);
/* After app_init: the leg whose command timeout SysTick checks (board_stm32_systick). */
void board_pins_stm32_attach(leg_t *leg);

#ifdef USE_HAL_DRIVER
/* uno-v0.3 App_EmergencySleep: every driver asleep, compares 0, TIM1 MOE off. Register writes
 * only: safe from fault handlers, NMI, Error_Handler and the CAN RX interrupt. */
void board_stm32_emergency_sleep(void);
/* SysTick, after HAL_IncTick: core's safety_check_timeout on the attached leg. */
void board_stm32_systick(void);
/* Raw node switch 0..7 (PC13 = bit 2, PB4 = bit 1, PB5 = bit 0; closed = 1), read live. */
uint8_t board_stm32_node_switch(void);
#endif
