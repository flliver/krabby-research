/*
 * Desk rig only (P2 B2): block the calling thread for a set time the way a camera SDK's
 * grab() does. The wait stays in C until its deadline: an interrupting signal (EINTR) only
 * restarts it, so a Python signal handler can't run until it returns, and a ctypes CDLL call
 * releases the GIL meanwhile. A Python time.sleep would run the handler mid-wait (PEP 475).
 * Not part of the board firmware.
 */
#include "rig_block.h"

#if defined(_WIN32)
#include <windows.h>

void krabby_rig_block_ms(uint32_t ms) {
    Sleep(ms);
}
#else
#include <errno.h>
#include <time.h>

void krabby_rig_block_ms(uint32_t ms) {
    struct timespec deadline;
    if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
        return;
    }
    deadline.tv_sec += (time_t)(ms / 1000u);
    deadline.tv_nsec += (long)(ms % 1000u) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000L;
    }
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL) == EINTR) {
        /* a signal arrived: keep waiting to the same deadline */
    }
}
#endif
