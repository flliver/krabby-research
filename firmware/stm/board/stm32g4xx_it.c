/**
 * Leg-board ISRs for krabby_leg_app (linked via cmake/cubemx_from_hw.cmake in place of
 * uno-v0.3/Src/stm32g4xx_it.c; the CubeMX HAL MSP still comes from uno-v0.3).
 *
 * Ported from uno-v0.3/Src/stm32g4xx_it.c: every fault handler puts every driver to sleep
 * (App_EmergencySleep) before spinning, and SysTick runs the command timeout after
 * HAL_IncTick (App_Tick there; core's safety_check_timeout here). NMI is added: Denny's
 * image leaves it on the startup Default_Handler, which spins with the bridges as they were.
 * USB_LP_IRQHandler is Denny's, unchanged (USB CDC console, plan D6).
 */
#include "main.h"
#include "stm32g4xx_it.h"

#include "board_pins_stm32.h"

extern FDCAN_HandleTypeDef hfdcan2;
extern PCD_HandleTypeDef hpcd_USB_FS;

void NMI_Handler(void) {
    board_stm32_emergency_sleep();
    while (1) {
    }
}

void HardFault_Handler(void) {
    board_stm32_emergency_sleep();
    while (1) {
    }
}

void MemManage_Handler(void) {
    board_stm32_emergency_sleep();
    while (1) {
    }
}

void BusFault_Handler(void) {
    board_stm32_emergency_sleep();
    while (1) {
    }
}

void UsageFault_Handler(void) {
    board_stm32_emergency_sleep();
    while (1) {
    }
}

void SysTick_Handler(void) {
    HAL_IncTick();
    board_stm32_systick();
}

void FDCAN2_IT0_IRQHandler(void) {
    HAL_FDCAN_IRQHandler(&hfdcan2);
}

void USB_LP_IRQHandler(void) {
    HAL_PCD_IRQHandler(&hpcd_USB_FS);
}
