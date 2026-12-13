#pragma once

#include <stdint.h>

#include "board.h"

/**
 * Decode one RX frame for this leg (main loop / sim step).
 *
 * SET_DUTY (0x100) carries all legs; apply this node's three joints from its slice
 * and refresh the command timeout. CALIBRATE (0x180 + leg_id) starts on-board
 * calibration for one joint. CONFIG_REQUEST (0x400 + leg_id) answers with
 * CONFIG_REPLY (0x480 + leg_id). An unprovisioned node (switch 0 or 7) ignores all.
 */
void can_handler_on_frame(leg_t *leg, uint32_t can_id, const uint8_t *data, uint8_t len);

/* Send one CONFIG_REPLY_n for this leg (request replies; the end-of-calibration report). */
void can_handler_send_config_reply(leg_t *leg, uint8_t seq, uint8_t op, uint8_t page, uint8_t field,
                                   unsigned result, int32_t value);
