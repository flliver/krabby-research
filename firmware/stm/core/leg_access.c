#include "board.h"

#include <stddef.h>
#include <string.h>

/* Exported copies of the board error flags so host tests read them instead of repeating them. */
const uint32_t krabby_board_error_sensor = KRABBY_BOARD_ERROR_SENSOR;
const uint32_t krabby_board_error_output = KRABBY_BOARD_ERROR_OUTPUT;

static int wire_joint(int motor) {
    return motor + 1;
}

void send_pwm(leg_t *leg, int motor, bool direction, int power_0_to_1000) {
    if (leg == NULL || leg->pins == NULL || leg->pins->send_pwm == NULL) {
        return;
    }
    leg->pins->send_pwm(leg->pins, wire_joint(motor), direction, power_0_to_1000);
}

void set_safe_state(leg_t *leg, int motor, bool brake) {
    if (leg == NULL || leg->pins == NULL || leg->pins->set_safe_state == NULL) {
        return;
    }
    leg->pins->set_safe_state(leg->pins, wire_joint(motor), brake);
}

uint16_t read_pot(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || leg->pins->read_pot == NULL) {
        return 0;
    }
    return leg->pins->read_pot(leg->pins, wire_joint(motor));
}

int32_t read_hall(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || leg->pins->read_hall == NULL) {
        return 0;
    }
    return leg->pins->read_hall(leg->pins, wire_joint(motor));
}

bool read_fault(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || leg->pins->read_fault == NULL) {
        return false;
    }
    return leg->pins->read_fault(leg->pins, wire_joint(motor));
}

void clear_fault(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || leg->pins->clear_fault == NULL) {
        return;
    }
    leg->pins->clear_fault(leg->pins, wire_joint(motor));
}

bool config_page_read(leg_t *leg, uint8_t *dst, size_t size) {
    if (leg == NULL || leg->pins == NULL || leg->pins->config_read == NULL || dst == NULL ||
        size > KRABBY_CONFIG_PAGE_BYTES) {
        return false;
    }
    return leg->pins->config_read(leg->pins, dst, size);
}

bool config_page_write(leg_t *leg, const uint8_t *src, size_t size) {
    if (leg == NULL || leg->pins == NULL || leg->pins->config_write == NULL || src == NULL ||
        size > KRABBY_CONFIG_PAGE_BYTES) {
        return false;
    }
    return leg->pins->config_write(leg->pins, src, size);
}

bool set_current_limit(leg_t *leg, int motor, int32_t vref_mv, uint16_t *dac_code) {
    if (leg == NULL || leg->pins == NULL || leg->pins->set_current_limit == NULL || dac_code == NULL) {
        return false;
    }
    return leg->pins->set_current_limit(leg->pins, wire_joint(motor), vref_mv, dac_code);
}

uint16_t read_current_ma(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || leg->pins->read_current_ma == NULL) {
        return 0;
    }
    return leg->pins->read_current_ma(leg->pins, wire_joint(motor));
}

void emergency_stop(leg_t *leg) {
    if (leg == NULL || leg->pins == NULL || leg->pins->emergency_stop == NULL) {
        return;
    }
    leg->pins->emergency_stop(leg->pins);
}

uint8_t read_board_errors(leg_t *leg) {
    if (leg == NULL || leg->pins == NULL || leg->pins->board_errors == NULL) {
        return 0u;
    }
    return leg->pins->board_errors(leg->pins);
}

uint32_t leg_now_ms(leg_t *leg) {
    if (leg == NULL || leg->pins == NULL || leg->pins->now_ms == NULL) {
        return 0;
    }
    return leg->pins->now_ms(leg->pins);
}

uint8_t read_node_switch(leg_t *leg) {
    if (leg == NULL || leg->pins == NULL || leg->pins->node_id == NULL) {
        return 0u;
    }
    return leg->pins->node_id(leg->pins);
}

bool read_adc_snapshot(leg_t *leg, board_adc_snapshot_t *out) {
    if (out == NULL) {
        return false;
    }
    memset(out, 0, sizeof(*out));
    if (leg == NULL || leg->pins == NULL || leg->pins->read_adc == NULL) {
        return false;
    }
    return leg->pins->read_adc(leg->pins, out);
}

bool read_uid(leg_t *leg, uint32_t uid[3]) {
    if (uid == NULL) {
        return false;
    }
    uid[0] = uid[1] = uid[2] = 0u;
    if (leg == NULL || leg->pins == NULL || leg->pins->read_uid == NULL) {
        return false;
    }
    return leg->pins->read_uid(leg->pins, uid);
}

void board_reboot(leg_t *leg) {
    if (leg == NULL || leg->pins == NULL || leg->pins->reboot == NULL) {
        return;
    }
    leg->pins->reboot(leg->pins);
}
