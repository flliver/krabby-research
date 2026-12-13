#pragma once

#include <stdint.h>

/*
 * Interrupt-masking critical section for state shared with interrupt context
 * (the SysTick command-timeout check, later CAN/USB RX). Nestable: save returns
 * the previous PRIMASK and restore puts it back (Denny's app_service.c pattern).
 * On the host (sim, unit tests) there are no interrupts; it is a compiler barrier.
 */
#if defined(__arm__)
static inline uint32_t krabby_irq_save(void) {
    uint32_t primask;
    __asm volatile("mrs %0, primask\n\tcpsid i" : "=r"(primask) : : "memory");
    return primask;
}

static inline void krabby_irq_restore(uint32_t primask) {
    __asm volatile("msr primask, %0" : : "r"(primask) : "memory");
}
#else
static inline uint32_t krabby_irq_save(void) {
    __asm__ volatile("" : : : "memory");
    return 0u;
}

static inline void krabby_irq_restore(uint32_t primask) {
    (void)primask;
    __asm__ volatile("" : : : "memory");
}
#endif
