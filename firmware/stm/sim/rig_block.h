#pragma once

#include <stdint.h>

/* Desk rig only: block the calling thread for ms milliseconds, restarting on EINTR. */
void krabby_rig_block_ms(uint32_t ms);
