#pragma once

#include <stdint.h>

#include "board.h"

/**
 * Periodic TX (monotonic now_ms).
 *
 * STATUS_<leg_id> (0x280 + leg_id) then TELEMETRY_<leg_id> (0x200 + leg_id) every 50 ms;
 * BOARD_INFO at 1 Hz.
 */
void telemetry_handler_tick(leg_t *leg, uint32_t now_ms);

/* One STATUS_<leg_id> / TELEMETRY_<leg_id> frame now (the 50 ms schedule calls both). */
void telemetry_handler_send_status(leg_t *leg, uint32_t now_ms);
void telemetry_handler_send_telemetry(leg_t *leg);
