/*
 * Configuration schema 4: defaults, validation, flash image codec and the
 * schema-2/3 migration, ported from uno-v0.3 App/Src/app_service.c (defaults,
 * valid_config, decode_stored, save_config, load_config, App_Request ops 4..8).
 * Changes from Denny's code: watchdog_timeout must be 1..255 (plan D2); requests
 * arrive as CONFIG_REQUEST (one int32 field at a time); and the SAVE/LOAD busy
 * rule is plan D5 (no applied duty and no calibration drive) instead of "armed".
 *
 * Concurrency: the configuration is written only from the main loop. Interrupt
 * context (the SysTick timeout check) only reads aligned int32 fields; whole-set
 * replacement happens inside a critical section so it never sees a torn set.
 */
#include "config.h"

#include <string.h>

#include "calibration.h"
#include "critical.h"
#include "krabby/board_ids.h"
#include "safety.h"

#define LEG_CONFIG_LEGACY_DATA_SIZE 192u
#define LEG_CONFIG_LEGACY_FIELDS 12u

typedef struct {
    leg_config_t cfg;
    bool no_config;
    uint16_t dac_code[3];
} leg_config_state_t;

const int32_t leg_config_default_vref_mv = LEG_CONFIG_DEFAULT_VREF_MV;

/* Six legs plus one slot for an unprovisioned node (leg_index 6). */
static leg_config_state_t s_cfg[KRABBY_LEG_COUNT + 1u];

static uint32_t get_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static void put_u32(uint8_t *p, uint32_t v) {
    memcpy(p, &v, sizeof(v));
}

uint32_t leg_config_crc32(const void *data, size_t size) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = ~0u;
    while (size-- > 0u) {
        crc ^= *p++;
        for (unsigned i = 0; i < 8u; i++) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xEDB88320u : 0u);
        }
    }
    return ~crc;
}

void leg_config_defaults(leg_config_t *cfg, unsigned page) {
    if (cfg == NULL || page >= LEG_CONFIG_PAGES) {
        return;
    }
    memset(cfg->f[page], 0, sizeof(cfg->f[page]));
    if (page == 0u) {
        cfg->f[0][LEG_CFG_WATCHDOG_TIMEOUT] = 25;
        cfg->f[0][LEG_CFG_BOARD_FILTER_SHIFT] = 3;
        cfg->f[0][LEG_CFG_NTC_NOMINAL_OHMS] = 10000;
        cfg->f[0][LEG_CFG_NTC_PULLUP_OHMS] = 10000;
        cfg->f[0][LEG_CFG_NTC_NOMINAL_MC] = 25000;
    } else {
        cfg->f[page][LEG_CFG_CURRENT_VREF_MV] = LEG_CONFIG_DEFAULT_VREF_MV;
        cfg->f[page][LEG_CFG_UPPER_LIMIT] = 4095;
        cfg->f[page][LEG_CFG_CALIBRATION_MIN] = LEG_CONFIG_DEFAULT_CAL_MIN;
        cfg->f[page][LEG_CFG_CALIBRATION_MAX] = LEG_CONFIG_DEFAULT_CAL_MAX;
        cfg->f[page][LEG_CFG_ADC_FILTER_SHIFT] = 3;
    }
}

void leg_config_defaults_all(leg_config_t *cfg) {
    for (unsigned page = 0; page < LEG_CONFIG_PAGES; page++) {
        leg_config_defaults(cfg, page);
    }
}

/* Denny's valid_config, except watchdog_timeout 0 is now invalid (D2). */
bool leg_config_valid(const leg_config_t *cfg) {
    if (cfg == NULL) {
        return false;
    }
    const int32_t (*c)[LEG_CONFIG_FIELDS] = cfg->f;
    if (c[0][0] || c[0][1] < 1 || c[0][1] > 255 || c[0][2] < 0 || c[0][2] > 60000 ||
        (c[0][2] && c[0][2] < 10) || c[0][3] < 0 || c[0][3] > 8) {
        return false;
    }
    if (c[0][4] < 0 || c[0][4] > 10000 || c[0][5] < 1 || c[0][5] > 1000000 || c[0][6] < 1 ||
        c[0][6] > 1000000 || c[0][7] < -50000 || c[0][7] > 150000) {
        return false;
    }
    for (unsigned f = 8; f < LEG_CONFIG_FIELDS; f++) {
        if (c[0][f]) {
            return false;
        }
    }
    for (unsigned i = 1; i < LEG_CONFIG_PAGES; i++) {
        if (c[i][0] || c[i][1] < 0 || c[i][1] > 1 || c[i][2] < 0 || c[i][2] > 1 || c[i][3] ||
            c[i][4] < 1 || c[i][4] > 3000 || c[i][5] >= c[i][6] || c[i][7] >= c[i][8] ||
            (c[i][13] && (c[i][5] < 0 || c[i][6] > 65535)) || c[i][9] < 0 || c[i][9] > 8 ||
            c[i][10] < 0 || c[i][10] > 1 || c[i][11] < 0 || c[i][11] > 1 || c[i][12] < 0 ||
            c[i][12] > 1 || c[i][13] < 0 || c[i][13] > 1) {
            return false;
        }
    }
    return true;
}

bool leg_config_field_in_range(unsigned page, unsigned field) {
    if (page >= LEG_CONFIG_PAGES) {
        return false;
    }
    return field < (page == 0u ? LEG_CONFIG_NODE_FIELDS : LEG_CONFIG_FIELDS);
}

size_t leg_config_encode_image(const leg_config_t *cfg, uint8_t *dst, size_t size) {
    if (cfg == NULL || dst == NULL || size < LEG_CONFIG_IMAGE_SIZE) {
        return 0u;
    }
    memcpy(dst + LEG_CONFIG_HEADER_SIZE, cfg->f, LEG_CONFIG_DATA_SIZE);
    put_u32(dst + 0, LEG_CONFIG_MAGIC);
    put_u32(dst + 4, LEG_CONFIG_SCHEMA);
    put_u32(dst + 8, LEG_CONFIG_DATA_SIZE);
    put_u32(dst + 12, leg_config_crc32(dst + LEG_CONFIG_HEADER_SIZE, LEG_CONFIG_DATA_SIZE));
    return LEG_CONFIG_IMAGE_SIZE;
}

/* Denny's decode_stored: schema 2/3 used four 12-field pages; schema 3 kept the
 * motor flags (output_reversed, normalized_limits) as node-page masks 8/9. */
bool leg_config_decode_image(const uint8_t *src, size_t size, leg_config_t *out) {
    if (src == NULL || out == NULL || size < LEG_CONFIG_HEADER_SIZE) {
        return false;
    }
    const uint32_t magic = get_u32(src + 0);
    const uint32_t version = get_u32(src + 4);
    const uint32_t data_size = get_u32(src + 8);
    const uint32_t crc = get_u32(src + 12);
    const uint8_t *data = src + LEG_CONFIG_HEADER_SIZE;
    leg_config_t decoded;
    if (magic != LEG_CONFIG_MAGIC) {
        return false;
    }
    if (version == LEG_CONFIG_SCHEMA && data_size == LEG_CONFIG_DATA_SIZE) {
        if (size < LEG_CONFIG_IMAGE_SIZE || crc != leg_config_crc32(data, LEG_CONFIG_DATA_SIZE)) {
            return false;
        }
        memcpy(decoded.f, data, LEG_CONFIG_DATA_SIZE);
    } else if ((version == 2u || version == 3u) && data_size == LEG_CONFIG_LEGACY_DATA_SIZE) {
        int32_t old[LEG_CONFIG_PAGES * LEG_CONFIG_LEGACY_FIELDS];
        if (size < LEG_CONFIG_HEADER_SIZE + LEG_CONFIG_LEGACY_DATA_SIZE ||
            crc != leg_config_crc32(data, LEG_CONFIG_LEGACY_DATA_SIZE)) {
            return false;
        }
        memcpy(old, data, sizeof(old));
        if (old[8] < 0 || old[8] > 7 || old[9] < 0 || old[9] > 7 ||
            (version == 2u && (old[8] || old[9]))) {
            return false;
        }
        memset(&decoded, 0, sizeof(decoded));
        for (unsigned p = 0; p < LEG_CONFIG_PAGES; p++) {
            memcpy(decoded.f[p], old + p * LEG_CONFIG_LEGACY_FIELDS,
                   LEG_CONFIG_LEGACY_FIELDS * sizeof(int32_t));
        }
        for (unsigned i = 0; i < 3u; i++) {
            decoded.f[i + 1u][LEG_CFG_OUTPUT_REVERSED] = (old[8] >> i) & 1;
            decoded.f[i + 1u][LEG_CFG_NORMALIZED_LIMITS] = (old[9] >> i) & 1;
        }
        decoded.f[0][8] = 0;
        decoded.f[0][9] = 0;
    } else {
        return false;
    }
    if (!leg_config_valid(&decoded)) {
        return false;
    }
    *out = decoded;
    return true;
}

/* ---- Runtime ---- */

static leg_config_state_t *slot(leg_t *leg) {
    if (leg == NULL || leg->leg_index > KRABBY_LEG_COUNT) {
        return NULL;
    }
    return &s_cfg[leg->leg_index];
}

static bool stored_image(leg_t *leg, leg_config_t *out) {
    uint8_t image[LEG_CONFIG_IMAGE_SIZE];
    if (!config_page_read(leg, image, sizeof(image))) {
        return false;
    }
    return leg_config_decode_image(image, sizeof(image), out);
}

static void replace_config(leg_config_state_t *st, const leg_config_t *next) {
    const uint32_t mask = krabby_irq_save();
    st->cfg = *next;
    krabby_irq_restore(mask);
}

/* Denny's apply_config: drives off and Hi-Z, then reprogram the current limits.
 * A config write also clears POT_STUCK and the fault latch (plan D4; Denny's
 * apply_config recomputes hw_error the same way). */
static unsigned apply_config(leg_t *leg, leg_config_state_t *st) {
    safety_disarm(leg);
    bool ok = true;
    for (int motor = 0; motor < 3; motor++) {
        uint16_t code = 0u;
        if (!set_current_limit(leg, motor, st->cfg.f[motor + 1][LEG_CFG_CURRENT_VREF_MV], &code)) {
            ok = false;
            code = 0u;
        }
        st->dac_code[motor] = code;
    }
    safety_on_config_applied(leg, ok);
    return ok ? LEG_CONFIG_RESULT_OK : LEG_CONFIG_RESULT_HARDWARE;
}

void leg_config_init(leg_t *leg) {
    leg_config_state_t *st = slot(leg);
    if (st == NULL) {
        return;
    }
    leg_config_t cfg;
    leg_config_defaults_all(&cfg);
    st->no_config = true;
    if (stored_image(leg, &cfg)) {
        st->no_config = false;
    }
    replace_config(st, &cfg);
    (void)apply_config(leg, st);
}

const leg_config_t *leg_config(leg_t *leg) {
    leg_config_state_t *st = slot(leg);
    return st == NULL ? NULL : &st->cfg;
}

int32_t leg_config_field(leg_t *leg, unsigned page, unsigned field) {
    leg_config_state_t *st = slot(leg);
    if (st == NULL || page >= LEG_CONFIG_PAGES || field >= LEG_CONFIG_FIELDS) {
        return 0;
    }
    return st->cfg.f[page][field];
}

bool leg_config_no_config(leg_t *leg) {
    leg_config_state_t *st = slot(leg);
    return st == NULL ? true : st->no_config;
}

uint16_t leg_config_dac_code(leg_t *leg, int motor) {
    leg_config_state_t *st = slot(leg);
    if (st == NULL || motor < 0 || motor > 2) {
        return 0u;
    }
    return st->dac_code[motor];
}

/* SAVE/LOAD busy rule (plan D5): only with every applied duty 0 and no calibration drive. */
static bool busy(leg_t *leg) {
    return !safety_save_allowed(leg);
}

/* Denny's save_config: Hi-Z during the flash erase, header programmed last (board),
 * then verify by reading the page back. */
static unsigned save_config(leg_t *leg, leg_config_state_t *st) {
    if (busy(leg)) {
        return LEG_CONFIG_RESULT_BUSY;
    }
    safety_disarm(leg);
    emergency_stop(leg);
    uint8_t image[LEG_CONFIG_IMAGE_SIZE];
    (void)leg_config_encode_image(&st->cfg, image, sizeof(image));
    const bool written = config_page_write(leg, image, sizeof(image));
    leg_config_t readback;
    st->no_config = !stored_image(leg, &readback);
    return written && !st->no_config ? LEG_CONFIG_RESULT_OK : LEG_CONFIG_RESULT_HARDWARE;
}

static unsigned load_config(leg_t *leg, leg_config_state_t *st) {
    if (busy(leg)) {
        return LEG_CONFIG_RESULT_BUSY;
    }
    leg_config_t cfg;
    if (!stored_image(leg, &cfg)) {
        st->no_config = true;
        return LEG_CONFIG_RESULT_NO_SAVED;
    }
    safety_disarm(leg);
    replace_config(st, &cfg);
    st->no_config = false;
    return apply_config(leg, st);
}

/* App_Request op 5 (app_service.c:451-474): validate the whole prospective dataset, then
 * disarm and apply. One field over CAN; a byte range of whole fields over USB. */
unsigned leg_config_set_fields(leg_t *leg, unsigned page, unsigned first, unsigned count,
                               const int32_t *values) {
    leg_config_state_t *st = slot(leg);
    if (st == NULL) {
        return LEG_CONFIG_RESULT_HARDWARE;
    }
    if (values == NULL || count == 0u || !leg_config_field_in_range(page, first) ||
        !leg_config_field_in_range(page, first + count - 1u)) {
        return LEG_CONFIG_RESULT_RANGE;
    }
    leg_config_t next = st->cfg;
    memcpy(&next.f[page][first], values, count * sizeof(int32_t));
    if (!leg_config_valid(&next)) {
        return LEG_CONFIG_RESULT_RANGE;
    }
    calibration_abort(leg);
    safety_disarm(leg);
    replace_config(st, &next);
    return apply_config(leg, st);
}

unsigned leg_config_request(leg_t *leg, unsigned op, unsigned page, unsigned field, int32_t value,
                            int32_t *value_out) {
    leg_config_state_t *st = slot(leg);
    int32_t out = 0;
    unsigned result = LEG_CONFIG_RESULT_RANGE;
    if (st == NULL) {
        result = LEG_CONFIG_RESULT_HARDWARE;
        goto finish;
    }
    switch (op) {
        case LEG_CONFIG_OP_GET:
            if (value != 0) {
                result = LEG_CONFIG_RESULT_FORMAT;
                break;
            }
            if (!leg_config_field_in_range(page, field)) {
                result = LEG_CONFIG_RESULT_RANGE;
                break;
            }
            out = st->cfg.f[page][field];
            result = LEG_CONFIG_RESULT_OK;
            break;
        case LEG_CONFIG_OP_SET:
            if (!leg_config_field_in_range(page, field)) {
                result = LEG_CONFIG_RESULT_RANGE;
                break;
            }
            result = leg_config_set_fields(leg, page, field, 1u, &value);
            out = st->cfg.f[page][field];
            break;
        case LEG_CONFIG_OP_SAVE:
            if (page || field || value) {
                result = LEG_CONFIG_RESULT_FORMAT;
                break;
            }
            result = save_config(leg, st);
            break;
        case LEG_CONFIG_OP_LOAD:
            if (page || field || value) {
                result = LEG_CONFIG_RESULT_FORMAT;
                break;
            }
            result = load_config(leg, st);
            break;
        case LEG_CONFIG_OP_DEFAULTS: {
            if (field || value) {
                result = LEG_CONFIG_RESULT_FORMAT;
                break;
            }
            if (page >= LEG_CONFIG_PAGES && page != LEG_CONFIG_PAGE_ALL) {
                result = LEG_CONFIG_RESULT_RANGE;
                break;
            }
            leg_config_t next = st->cfg;
            if (page == LEG_CONFIG_PAGE_ALL) {
                leg_config_defaults_all(&next);
            } else {
                leg_config_defaults(&next, page);
            }
            calibration_abort(leg);
            safety_disarm(leg);
            replace_config(st, &next);
            result = apply_config(leg, st);
            break;
        }
        default:
            result = LEG_CONFIG_RESULT_RANGE;
            break;
    }
finish:
    if (value_out != NULL) {
        *value_out = out;
    }
    return result;
}

unsigned leg_config_store_calibration(leg_t *leg, int motor, int32_t cal_min, int32_t cal_max) {
    leg_config_state_t *st = slot(leg);
    if (st == NULL || motor < 0 || motor > 2) {
        return LEG_CONFIG_RESULT_RANGE;
    }
    leg_config_t next = st->cfg;
    next.f[motor + 1][LEG_CFG_CALIBRATION_MIN] = cal_min;
    next.f[motor + 1][LEG_CFG_CALIBRATION_MAX] = cal_max;
    if (!leg_config_valid(&next)) {
        return LEG_CONFIG_RESULT_RANGE;
    }
    replace_config(st, &next);
    return save_config(leg, st);
}
