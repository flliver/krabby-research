#include "board_pins_isaac.h"

#include <stddef.h>
#include <string.h>

#define KRABBY_ISAAC_NODES 8 /* switch positions 0..7; 0 and 7 are unprovisioned */
#define KRABBY_ISAACS_JOINTS 3

typedef struct {
    board_pins_t base;
    uint8_t node_id;
    float duty[KRABBY_ISAACS_JOINTS];
    bool brake[KRABBY_ISAACS_JOINTS];
    uint16_t pot[KRABBY_ISAACS_JOINTS];
    int32_t hall[KRABBY_ISAACS_JOINTS];
    bool fault[KRABBY_ISAACS_JOINTS];      /* injected nFAULT condition; only tests clear it */
    bool fault_seen[KRABBY_ISAACS_JOINTS]; /* the board's sticky fault-seen record */
    uint16_t current_ma[KRABBY_ISAACS_JOINTS];
    uint16_t dac_code[KRABBY_ISAACS_JOINTS];
    uint8_t board_errors; /* KRABBY_BOARD_ERROR_* injected by tests */
    /* In-memory stand-in for the 4 KiB configuration flash page (erased = 0xFF). */
    uint8_t config_page[KRABBY_CONFIG_PAGE_BYTES];
    uint32_t config_writes;
    bool config_last_write_hiz;
    uint32_t reboots; /* USB REBOOT_NOW resets requested (the sim does not reset itself) */
} isaac_pins_t;

static isaac_pins_t s_pins[KRABBY_ISAAC_NODES];
static int s_sim_tick_ms;

/* s_pins index (= node switch value) for a pins pointer, or -1. */
int board_pins_isaac_slot(const board_pins_t *pins) {
    if (pins == NULL) {
        return -1;
    }
    const isaac_pins_t *isaac = (const isaac_pins_t *)pins;
    if (isaac < &s_pins[0] || isaac >= &s_pins[KRABBY_ISAAC_NODES]) {
        return -1;
    }
    return (int)(isaac - &s_pins[0]);
}

static isaac_pins_t *pins_of(const board_pins_t *pins) {
    const int slot = board_pins_isaac_slot(pins);
    return slot < 0 ? NULL : &s_pins[slot];
}

static isaac_pins_t *pins_of_leg(leg_t *leg, int motor) {
    if (leg == NULL || motor < 0 || motor >= KRABBY_ISAACS_JOINTS) {
        return NULL;
    }
    return pins_of(leg->pins);
}

/* A reset sleeps every driver and forgets what the board saw; an injected fault condition
 * persists (like the pot), so it re-latches once a driver is awake again. */
static void isaac_init(board_pins_t *self) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    memset(isaac->duty, 0, sizeof(isaac->duty));
    memset(isaac->brake, 0, sizeof(isaac->brake));
    memset(isaac->fault_seen, 0, sizeof(isaac->fault_seen));
}

static uint8_t isaac_node_id(board_pins_t *self) {
    return ((isaac_pins_t *)self)->node_id;
}

static uint32_t isaac_now_ms(board_pins_t *self) {
    (void)self;
    return (uint32_t)s_sim_tick_ms;
}

static void isaac_send_pwm(board_pins_t *self, int joint, bool direction, int power) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return;
    }
    const int mi = joint - 1;
    float signed_duty = (float)power / 1000.0f;
    if (!direction) {
        signed_duty = -signed_duty;
    }
    isaac->duty[mi] = signed_duty;
}

static void isaac_set_safe_state(board_pins_t *self, int joint, bool brake) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return;
    }
    isaac->brake[joint - 1] = brake;
}

static uint16_t isaac_read_pot(board_pins_t *self, int joint) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return 0;
    }
    return isaac->pot[joint - 1];
}

static int32_t isaac_read_hall(board_pins_t *self, int joint) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return 0;
    }
    return isaac->hall[joint - 1];
}

/* Qualified like the MCU's stm32_read_fault: an asleep (Hi-Z) driver's nFAULT does not
 * count. Awake = driving or held in brake (the sim has no wake delay). A qualified fault is
 * remembered (the MCU's fault-seen bit) until clear_fault. */
static bool isaac_read_fault(board_pins_t *self, int joint) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return false;
    }
    const int mi = joint - 1;
    const bool awake = isaac->duty[mi] != 0.0f || isaac->brake[mi];
    if (awake && isaac->fault[mi]) {
        isaac->fault_seen[mi] = true;
    }
    return isaac->fault_seen[mi];
}

/* Config-write clear: forget the fault-seen record. The injected condition stays; core has
 * already put the driver to sleep (the DRV8262 reset). */
static void isaac_clear_fault(board_pins_t *self, int joint) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return;
    }
    isaac->fault_seen[joint - 1] = false;
}

static bool isaac_config_read(board_pins_t *self, uint8_t *dst, size_t size) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (dst == NULL || size > sizeof(isaac->config_page)) {
        return false;
    }
    memcpy(dst, isaac->config_page, size);
    return true;
}

static bool isaac_config_write(board_pins_t *self, const uint8_t *src, size_t size) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (src == NULL || size > sizeof(isaac->config_page)) {
        return false;
    }
    bool hiz = true;
    for (int i = 0; i < KRABBY_ISAACS_JOINTS; i++) {
        hiz = hiz && isaac->duty[i] == 0.0f && !isaac->brake[i];
    }
    isaac->config_last_write_hiz = hiz;
    memset(isaac->config_page, 0xFF, sizeof(isaac->config_page));
    memcpy(isaac->config_page, src, size);
    isaac->config_writes++;
    return true;
}

/* Same code the board computes: DAC VDD 3.3 V, VREF attenuated by 100k/(100k+1k). */
static bool isaac_set_current_limit(board_pins_t *self, int joint, int32_t vref_mv, uint16_t *dac_code) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS || dac_code == NULL || vref_mv < 0) {
        return false;
    }
    const uint32_t code = ((uint32_t)vref_mv * 4096u * 101u + 165000u) / (3300u * 100u);
    if (code > 4095u) {
        return false;
    }
    isaac->dac_code[joint - 1] = (uint16_t)code;
    *dac_code = (uint16_t)code;
    return true;
}

static uint16_t isaac_read_current_ma(board_pins_t *self, int joint) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    if (joint < 1 || joint > KRABBY_ISAACS_JOINTS) {
        return 0;
    }
    return isaac->current_ma[joint - 1];
}

static void isaac_emergency_stop(board_pins_t *self) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    memset(isaac->duty, 0, sizeof(isaac->duty));
    memset(isaac->brake, 0, sizeof(isaac->brake));
}

static uint8_t isaac_board_errors(board_pins_t *self) {
    return ((isaac_pins_t *)self)->board_errors;
}

/* The sim's ADC model: raw = filtered; pot channels carry the sim pot, IPROPI channels the
 * code the board would read for the sim current (inverse of the board's mA conversion);
 * NTC and VBUS read 0. One sample group per sim millisecond, no errors. */
static bool isaac_read_adc(board_pins_t *self, board_adc_snapshot_t *out) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    memset(out, 0, sizeof(*out));
    for (int m = 0; m < KRABBY_ISAACS_JOINTS; m++) {
        const uint64_t ipropi = (uint64_t)isaac->current_ma[m] * 4095u * 1430u * 212u / (3300u * 1000000u);
        out->raw[KRABBY_ADC_CH_IPROPI(m)] = (uint16_t)(ipropi > 4095u ? 4095u : ipropi);
        out->raw[KRABBY_ADC_CH_POT(m)] = isaac->pot[m];
    }
    memcpy(out->filtered, out->raw, sizeof(out->filtered));
    out->samples = (uint32_t)s_sim_tick_ms;
    return true;
}

/* A fixed per-switch identity for the sim twin (no silicon): "KRAB", "SIM\0", node. */
static bool isaac_read_uid(board_pins_t *self, uint32_t uid[3]) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    uid[0] = 0x4B524142u;
    uid[1] = 0x53494D00u;
    uid[2] = isaac->node_id;
    return true;
}

static void isaac_reboot(board_pins_t *self) {
    isaac_pins_t *isaac = (isaac_pins_t *)self;
    memset(isaac->duty, 0, sizeof(isaac->duty));
    memset(isaac->brake, 0, sizeof(isaac->brake));
    isaac->reboots++;
}

static void bind_isaac_vtable(isaac_pins_t *isaac) {
    isaac->base.init = isaac_init;
    isaac->base.node_id = isaac_node_id;
    isaac->base.now_ms = isaac_now_ms;
    isaac->base.send_pwm = isaac_send_pwm;
    isaac->base.set_safe_state = isaac_set_safe_state;
    isaac->base.read_pot = isaac_read_pot;
    isaac->base.read_hall = isaac_read_hall;
    isaac->base.read_fault = isaac_read_fault;
    isaac->base.clear_fault = isaac_clear_fault;
    isaac->base.config_read = isaac_config_read;
    isaac->base.config_write = isaac_config_write;
    isaac->base.set_current_limit = isaac_set_current_limit;
    isaac->base.read_current_ma = isaac_read_current_ma;
    isaac->base.emergency_stop = isaac_emergency_stop;
    isaac->base.board_errors = isaac_board_errors;
    isaac->base.read_adc = isaac_read_adc;
    isaac->base.read_uid = isaac_read_uid;
    isaac->base.reboot = isaac_reboot;
}

board_pins_t *board_pins_isaac_create(uint8_t node_id) {
    if (node_id >= KRABBY_ISAAC_NODES) {
        return NULL;
    }
    isaac_pins_t *isaac = &s_pins[node_id];
    memset(isaac, 0, sizeof(*isaac));
    memset(isaac->config_page, 0xFF, sizeof(isaac->config_page));
    isaac->node_id = node_id;
    bind_isaac_vtable(isaac);
    return &isaac->base;
}

void krabby_sim_set_tick_ms(int ms) {
    s_sim_tick_ms = ms;
}

float read_applied_duty(leg_t *leg, int motor) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    return isaac == NULL ? 0.0f : isaac->duty[motor];
}

void krabby_sim_set_pot(leg_t *leg, int motor, uint16_t raw) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    if (isaac != NULL) {
        isaac->pot[motor] = raw;
    }
}

void krabby_sim_set_hall(leg_t *leg, int motor, int32_t count) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    if (isaac != NULL) {
        isaac->hall[motor] = count;
    }
}

float krabby_sim_get_duty(leg_t *leg, int motor) {
    return read_applied_duty(leg, motor);
}

void krabby_sim_set_fault(leg_t *leg, int motor, int fault) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    if (isaac != NULL) {
        isaac->fault[motor] = fault != 0;
    }
}

int krabby_sim_get_safe_brake(leg_t *leg, int motor) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    return isaac != NULL && isaac->brake[motor] ? 1 : 0;
}

void krabby_sim_set_current_ma(leg_t *leg, int motor, uint16_t ma) {
    isaac_pins_t *isaac = pins_of_leg(leg, motor);
    if (isaac != NULL) {
        isaac->current_ma[motor] = ma;
    }
}

void krabby_sim_set_board_errors(leg_t *leg, uint8_t flags) {
    isaac_pins_t *isaac = pins_of_leg(leg, 0);
    if (isaac != NULL) {
        isaac->board_errors = flags;
    }
}

int krabby_sim_config_page_load(board_pins_t *pins, const uint8_t *data, size_t size) {
    isaac_pins_t *isaac = pins_of(pins);
    if (isaac == NULL || data == NULL || size > sizeof(isaac->config_page)) {
        return -1;
    }
    memset(isaac->config_page, 0xFF, sizeof(isaac->config_page));
    memcpy(isaac->config_page, data, size);
    return 0;
}

int krabby_sim_config_page_read(board_pins_t *pins, uint8_t *dst, size_t size) {
    isaac_pins_t *isaac = pins_of(pins);
    if (isaac == NULL || dst == NULL || size > sizeof(isaac->config_page)) {
        return -1;
    }
    memcpy(dst, isaac->config_page, size);
    return 0;
}

uint32_t krabby_sim_config_write_count(board_pins_t *pins) {
    isaac_pins_t *isaac = pins_of(pins);
    return isaac == NULL ? 0u : isaac->config_writes;
}

int krabby_sim_config_last_write_hiz(board_pins_t *pins) {
    isaac_pins_t *isaac = pins_of(pins);
    return isaac != NULL && isaac->config_last_write_hiz ? 1 : 0;
}

uint32_t krabby_sim_reboot_count(board_pins_t *pins) {
    isaac_pins_t *isaac = pins_of(pins);
    return isaac == NULL ? 0u : isaac->reboots;
}
