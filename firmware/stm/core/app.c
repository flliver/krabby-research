#include "app.h"

#include <stddef.h>

#include "board_can.h"
#include "calibration.h"
#include "can_handler.h"
#include "config.h"
#include "krabby/board_ids.h"
#include "safety.h"
#include "telemetry_handler.h"
#include "usb_console.h"

void app_init(leg_t *leg, board_pins_t *pins) {
    if (leg == NULL) {
        return;
    }
    leg->pins = pins;
    leg->joint_count = 3;
    /* Switch 0 or 7 (or no pins) = unprovisioned: no leg slice, never drives (D8). */
    leg->leg_index = KRABBY_LEG_INDEX_UNASSIGNED;
    if (pins != NULL) {
        if (pins->init != NULL) {
            pins->init(pins);
        }
        if (pins->node_id != NULL) {
            const uint8_t node = pins->node_id(pins);
            if (node >= 1u && node <= KRABBY_LEG_COUNT) {
                leg->leg_index = (uint8_t)(node - 1u);
            }
        }
    }
    can_init(leg);
    calibration_init(leg);
    safety_init(leg);
    leg_config_init(leg);
    usb_console_init(leg);
}

void app_tick(leg_t *leg, uint32_t now_ms) {
    if (leg == NULL) {
        return;
    }
    /* One core clock: everything this tick (SET_DUTY stamps, timeout, stuck-pot,
     * calibration, telemetry) uses now_ms. */
    safety_set_clock(leg, now_ms);
    uint32_t can_id = 0;
    uint8_t data[64];
    uint8_t len = 0;
    while (can_receive(leg, &can_id, data, &len)) {
        can_handler_on_frame(leg, can_id, data, len);
    }
    calibration_tick(leg, now_ms);
    safety_tick(leg, now_ms);
    telemetry_handler_tick(leg, now_ms);
    usb_console_tick(leg, now_ms);
}
