/**
 * Leg-board ISRs for krabby_leg_app (linked via cmake/cubemx_from_hw.cmake in place of
 * uno-v0.3/Src/stm32g4xx_it.c; the CubeMX HAL MSP still comes from uno-v0.3).
 *
 * Ported from uno-v0.3/Src/stm32g4xx_it.c: every fault handler puts every driver to sleep
 * (App_EmergencySleep) before spinning, and SysTick runs the command timeout after
 * HAL_IncTick (App_Tick there; core's safety_check_timeout here). NMI is added: Denny's
 * image leaves it on the startup Default_Handler, which spins with the bridges as they were.
 * The one NMI that returns is a double-ECC error inside the config page (see below).
 * USB_LP_IRQHandler is Denny's, unchanged (USB CDC console, plan D6).
 */
#include "main.h"
#include "stm32g4xx_it.h"

#include "board_pins_stm32.h"
#include "board_pins.h"
#include "hw_handles.h"

extern FDCAN_HandleTypeDef hfdcan2;
extern PCD_HandleTypeDef hpcd_USB_FS;

/* A flash double-ECC error (RM0440 FLASH_ECCR: ECCD, or ECCD2 for the upper 64 bits of a
 * 128-bit read with DBANK=0) raises an NMI. A config SAVE interrupted by power loss can
 * leave such a doubleword in page 31. If the failing address is inside the config page
 * (single bank, DBANK=0: ADDR_ECC is the byte offset from 0x08000000, BK_ECC and SYSF_ECC
 * clear), clear the flag and return: the read completes with garbage, the config CRC
 * rejects it and the board boots on defaults with NO_CONFIG. The app never executes from
 * that page, so returning cannot loop on a fetch. Any other NMI sleeps and spins. */
static int krabby_config_page_ecc_nmi(void) {
    const uint32_t eccr = FLASH->ECCR;
    const uint32_t detected = eccr & (FLASH_ECCR_ECCD | FLASH_ECCR_ECCD2);
    if (detected == 0U || READ_BIT(FLASH->OPTR, FLASH_OPTR_DBANK) != 0U ||
        (eccr & (FLASH_ECCR_BK_ECC | FLASH_ECCR_SYSF_ECC)) != 0U) {
        return 0;
    }
    const uint32_t offset = (eccr & FLASH_ECCR_ADDR_ECC_Msk) >> FLASH_ECCR_ADDR_ECC_Pos;
    const uint32_t page = KRABBY_CONFIG_BASE - FLASH_BASE;
    if (offset < page || offset >= page + KRABBY_CONFIG_PAGE_BYTES) {
        return 0;
    }
    /* ECCD/ECCD2 are write-1-to-clear: keep ECCIE, write 1 only to the detection flags. */
    FLASH->ECCR = (eccr & FLASH_ECCR_ECCIE) | detected;
    return 1;
}

void NMI_Handler(void) {
    if (krabby_config_page_ecc_nmi()) {
        return;
    }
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
