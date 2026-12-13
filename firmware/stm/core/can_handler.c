/*
 * RX path: SET_DUTY (0x100), per-leg CALIBRATE and CONFIG_REQUEST (see krabby.dbc).
 * TX here: CONFIG_REPLY (request replies and the end-of-calibration report, calibration.h).
 * SET_DUTY carries all legs; this node reads its leg_id slice. The others are per leg.
 */
#include "can_handler.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "board_can.h"
#include "calibration.h"
#include "config.h"
#include "krabby.h"
#include "krabby/board_ids.h"
#include "safety.h"

static int16_t raw_duty_at(const struct krabby_set_duty_t *msg, uint8_t leg_index, uint8_t joint_index) {
    const int16_t *fields = &msg->l1_j1;
    return fields[(size_t)leg_index * 3u + (size_t)joint_index];
}

static void handle_set_duty(leg_t *leg, const uint8_t *data, uint8_t len) {
    struct krabby_set_duty_t msg;
    if (len < KRABBY_SET_DUTY_LENGTH) {
        return;
    }
    if (krabby_set_duty_unpack(&msg, data, (size_t)len) < 0) {
        return;
    }
    int16_t duty[KRABBY_JOINTS_PER_LEG];
    for (uint8_t joint_index = 0; joint_index < KRABBY_JOINTS_PER_LEG; joint_index++) {
        duty[joint_index] = raw_duty_at(&msg, leg->leg_index, joint_index);
    }
    safety_on_set_duty(leg, duty, safety_clock(leg));
}

/* Joint 1 (yaw) is allowed (D5); the host CLI gates it behind --yaw-ok. */
static void handle_calibrate(leg_t *leg, const uint8_t *data, uint8_t len) {
    if (len < 1u) {
        return;
    }
    const uint8_t joint_id = data[0];
    calibration_on_command(leg, joint_id);
}

/* CONFIG_REQUEST_n / CONFIG_REPLY_n share one layout for every n (krabby.dbc), so the
 * _1 codec serves all six legs; the frame ID carries the leg. */
void can_handler_send_config_reply(leg_t *leg, uint8_t seq, uint8_t op, uint8_t page, uint8_t field,
                                   unsigned result, int32_t value) {
    if (leg == NULL || leg->leg_index >= KRABBY_LEG_COUNT) {
        return;
    }
    struct krabby_config_reply_1_t reply;
    memset(&reply, 0, sizeof(reply));
    reply.seq = seq;
    reply.op = op;
    reply.page = page;
    reply.field = field;
    reply.result = (uint8_t)result;
    reply.value = value;
    uint8_t buf[KRABBY_CONFIG_REPLY_1_LENGTH];
    const int packed = krabby_config_reply_1_pack(buf, &reply, sizeof(buf));
    if (packed < 0) {
        return;
    }
    const krabby_leg_index_t leg_index = (krabby_leg_index_t)leg->leg_index;
    (void)can_send(leg, krabby_can_config_reply_id_for_index(leg_index), buf, (uint8_t)packed);
}

static void handle_config_request(leg_t *leg, const uint8_t *data, uint8_t len) {
    struct krabby_config_request_1_t req;
    memset(&req, 0, sizeof(req));
    unsigned result;
    int32_t value = 0;
    if (len < KRABBY_CONFIG_REQUEST_1_LENGTH || krabby_config_request_1_unpack(&req, data, (size_t)len) < 0) {
        result = LEG_CONFIG_RESULT_FORMAT;
    } else {
        result = leg_config_request(leg, req.op, req.page, req.field, req.value, &value);
    }
    can_handler_send_config_reply(leg, req.seq, req.op, req.page, req.field, result, value);
}

void can_handler_on_frame(leg_t *leg, uint32_t can_id, const uint8_t *data, uint8_t len) {
    if (leg == NULL || data == NULL || safety_node_invalid(leg)) {
        return;
    }
    if (can_id == krabby_can_set_duty_id()) {
        handle_set_duty(leg, data, len);
        return;
    }
    const krabby_leg_index_t leg_index = (krabby_leg_index_t)leg->leg_index;
    if (can_id == krabby_can_calibrate_id_for_index(leg_index)) {
        handle_calibrate(leg, data, len);
        return;
    }
    if (can_id == krabby_can_config_request_id_for_index(leg_index)) {
        handle_config_request(leg, data, len);
    }
}
