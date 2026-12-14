/*
 * USB CDC console (plan D6). See usb_console.h. Each function names the uno-v0.3 lines it
 * ports (App/Src/app_service.c unless noted) so a reviewer can diff.
 */
#include "usb_console.h"

#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "calibration.h"
#include "config.h"
#include "krabby/board_ids.h"
#include "safety.h"

/* Exported copies so host tests read them instead of repeating numbers. */
const uint32_t krabby_usb_reboot_window_ms = KRABBY_USB_REBOOT_WINDOW_MS;
const uint32_t krabby_usb_reboot_delay_ms = KRABBY_USB_REBOOT_DELAY_MS;

typedef struct {
    /* CDC_AppPoll line assembly (usbd_cdc_if.c:374-377). */
    char line[KRABBY_USB_LINE_MAX];
    uint16_t used;
    bool discard;
    uint32_t line_epoch;
    uint32_t drops;
    /* Two-stage reboot (app_service.c:36-37). */
    bool reboot_authorized;
    bool reboot_pending;
    uint32_t reboot_deadline;
    uint32_t reboot_at;
} usb_console_state_t;

/* Six legs plus one slot for an unprovisioned node (leg_index 6): its console still works. */
static usb_console_state_t s_usb[KRABBY_LEG_COUNT + 1u];

static usb_console_state_t *state_for(leg_t *leg) {
    if (leg == NULL || leg->leg_index > KRABBY_LEG_COUNT) {
        return NULL;
    }
    return &s_usb[leg->leg_index];
}

static int due(uint32_t now, uint32_t when) {
    return (int32_t)(now - when) >= 0;
}

static void u32put(uint8_t *p, uint32_t v) {
    memcpy(p, &v, 4);
}

static uint32_t u32get(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* ---- text output (replaces Denny's snprintf: no printf family in the image) ---- */

typedef struct {
    char *buf;
    size_t size;
    size_t n;
} text_t;

static void put_str(text_t *t, const char *s) {
    while (*s != '\0' && t->n + 1u < t->size) {
        t->buf[t->n++] = *s++;
    }
    if (t->size > 0u) {
        t->buf[t->n] = '\0';
    }
}

static void put_u32(text_t *t, uint32_t v) {
    char digits[11];
    unsigned i = sizeof(digits);
    digits[--i] = '\0';
    do {
        digits[--i] = (char)('0' + v % 10u);
        v /= 10u;
    } while (v != 0u);
    put_str(t, &digits[i]);
}

static unsigned text_reply(char *out, size_t size, const char *s) {
    text_t t = {out, size, 0u};
    put_str(&t, s);
    return (unsigned)t.n;
}

/* ---- STATUS / SENSORS payloads ---- */

/* Owner command (raw 0.001 duty) in Denny's int8 units, rounded; exact inverse of to_raw. */
static int8_t to_int8(int16_t raw) {
    const int32_t scaled = (int32_t)raw * 127;
    return (int8_t)((scaled + (scaled >= 0 ? 500 : -500)) / 1000);
}

/* Denny's int8 MOTOR value (-127..127, abs(cmd)/127 duty) in raw 0.001 duty, rounded. */
static int16_t to_raw(int8_t value) {
    const int32_t scaled = (int32_t)value * KRABBY_DUTY_FULL_SCALE;
    return (int16_t)((scaled + (scaled >= 0 ? 63 : -63)) / 127);
}

static bool board_ready(leg_t *leg) {
    return !safety_hw_error(leg) && safety_board_errors(leg) == 0u;
}

/* node_status (:347-350) on the merged state. */
static uint8_t node_status(leg_t *leg, const usb_console_state_t *st) {
    const uint8_t errors = safety_board_errors(leg);
    uint8_t flags = board_ready(leg) ? KRABBY_USB_NODE_READY : 0u;
    if (leg_config_no_config(leg)) {
        flags |= KRABBY_USB_NODE_NO_CONFIG;
    }
    if (safety_usb_timed_out(leg)) {
        flags |= KRABBY_USB_NODE_WATCHDOG_TIMEOUT;
    }
    if (safety_usb_armed(leg)) {
        flags |= KRABBY_USB_NODE_ARMED;
    }
    if (safety_hw_error(leg) || safety_fault_latched(leg) || safety_node_invalid(leg) ||
        (errors & KRABBY_BOARD_ERROR_OUTPUT) != 0u) {
        flags |= KRABBY_USB_NODE_HARDWARE_INHIBIT;
    }
    if ((errors & KRABBY_BOARD_ERROR_SENSOR) != 0u) {
        flags |= KRABBY_USB_NODE_SENSOR_ERROR;
    }
    if (st->drops != 0u) {
        flags |= KRABBY_USB_NODE_TRANSPORT_OVERFLOW;
    }
    return flags;
}

/* motor_status (:331-346): Denny's bits from core's STATUS flags. INHIBITED also when no
 * owner drives (Denny: !armed). */
static uint8_t motor_status(leg_t *leg, int motor) {
    const uint8_t flags = safety_motor_flags(leg, motor);
    uint8_t out = board_ready(leg) ? KRABBY_USB_MOTOR_READY : 0u;
    if (flags & KRABBY_MOTOR_FLAG_ACTIVE) {
        out |= KRABBY_USB_MOTOR_ACTIVE;
    }
    if (flags & KRABBY_MOTOR_FLAG_LOWER) {
        out |= KRABBY_USB_MOTOR_LOWER;
    }
    if (flags & KRABBY_MOTOR_FLAG_UPPER) {
        out |= KRABBY_USB_MOTOR_UPPER;
    }
    if (flags & KRABBY_MOTOR_FLAG_DRIVER_FAULT) {
        out |= KRABBY_USB_MOTOR_DRIVER_FAULT;
    }
    if ((flags & KRABBY_MOTOR_FLAG_INHIBITED) || !(safety_cmd_live(leg) || safety_usb_armed(leg))) {
        out |= KRABBY_USB_MOTOR_INHIBITED;
    }
    if (flags & KRABBY_MOTOR_FLAG_POT_STUCK) {
        out |= KRABBY_USB_MOTOR_POT_STUCK;
    }
    return out;
}

/* status_payload (:351-363): uptime, node switch, flags, int8 commands, ADC counters, drops. */
static unsigned status_payload(leg_t *leg, const usb_console_state_t *st, uint8_t *p, uint32_t now_ms) {
    board_adc_snapshot_t adc;
    (void)read_adc_snapshot(leg, &adc);
    u32put(p, now_ms);
    p[4] = read_node_switch(leg);
    p[5] = node_status(leg, st);
    for (int i = 0; i < 3; i++) {
        p[6 + i] = motor_status(leg, i);
        p[9 + i] = (uint8_t)to_int8(safety_command(leg, i));
    }
    u32put(p + 12, adc.samples);
    u32put(p + 16, adc.errors);
    u32put(p + 20, st->drops);
    return 24u;
}

/* position (:315-327): report_mode 1 = calibrated 0..65535 (saturated), else native. */
static int32_t position(leg_t *leg, int motor) {
    const int32_t fb = safety_feedback(leg, motor);
    const unsigned page = (unsigned)motor + 1u;
    if (!leg_config_field(leg, page, LEG_CFG_REPORT_MODE)) {
        return fb;
    }
    const int64_t lo = leg_config_field(leg, page, LEG_CFG_CALIBRATION_MIN);
    const int64_t hi = leg_config_field(leg, page, LEG_CFG_CALIBRATION_MAX);
    const int64_t scaled = ((int64_t)fb - lo) * 65535 / (hi - lo);
    return scaled < 0 ? 0 : scaled > 65535 ? 65535 : (int32_t)scaled;
}

/* sensor_payload (:364-400), nine LE words. */
static unsigned sensor_payload(leg_t *leg, unsigned page, uint8_t *p) {
    board_adc_snapshot_t adc;
    (void)read_adc_snapshot(leg, &adc);
    if (page == 0u) {
        const uint32_t ntc = adc.filtered[KRABBY_ADC_CH_NTC];
        const uint32_t vbus = adc.filtered[KRABBY_ADC_CH_VBUS];
        const int32_t beta = leg_config_field(leg, 0u, LEG_CFG_NTC_BETA);
        const int32_t nominal_ohms = leg_config_field(leg, 0u, LEG_CFG_NTC_NOMINAL_OHMS);
        const int32_t pullup_ohms = leg_config_field(leg, 0u, LEG_CFG_NTC_PULLUP_OHMS);
        const int32_t nominal_mc = leg_config_field(leg, 0u, LEG_CFG_NTC_NOMINAL_MC);
        u32put(p, adc.raw[KRABBY_ADC_CH_NTC]);
        u32put(p + 4, ntc);
        u32put(p + 8, adc.raw[KRABBY_ADC_CH_VBUS]);
        u32put(p + 12, vbus);
        u32put(p + 16, vbus * 3300u * 150u / (4095u * 82u));
        u32put(p + 20, ntc >= 4095u ? UINT32_MAX : (uint32_t)((uint64_t)pullup_ohms * ntc / (4095u - ntc)));
        u32put(p + 24, adc.samples);
        u32put(p + 28, adc.errors);
        int32_t temp = INT32_MIN;
        if (beta && ntc > 0u && ntc < 4095u) {
            const float resistance = (float)pullup_ohms * (float)ntc / (float)(4095u - ntc);
            const float kelvin = 1.0f / (1.0f / (273.15f + (float)nominal_mc / 1000.0f) +
                                         logf(resistance / (float)nominal_ohms) / (float)beta);
            const float milli = (kelvin - 273.15f) * 1000.0f;
            if (isfinite(milli) && milli >= -100000.0f && milli <= 250000.0f) {
                temp = (int32_t)milli;
            }
        }
        u32put(p + 32, (uint32_t)temp);
        return 36u;
    }
    const int i = (int)page - 1;
    const uint32_t current = adc.filtered[KRABBY_ADC_CH_IPROPI(i)];
    u32put(p, adc.raw[KRABBY_ADC_CH_IPROPI(i)]);
    u32put(p + 4, current);
    u32put(p + 8, current * 3300u / 4095u);
    u32put(p + 12, adc.raw[KRABBY_ADC_CH_POT(i)]);
    u32put(p + 16, read_pot(leg, i));
    u32put(p + 20, (uint32_t)read_hall(leg, i));
    u32put(p + 24, (uint32_t)position(leg, i));
    u32put(p + 28, leg_config_dac_code(leg, i));
    /* The board's nominal IPROPI conversion (1.43k, 212 uA/A), as STATUS current_ma. */
    u32put(p + 32, read_current_ma(leg, i));
    return 36u;
}

/* ---- App_Request (:401-576) ---- */

unsigned usb_console_request(leg_t *leg, const uint8_t *in, unsigned len, uint8_t out[KRABBY_USB_PACKET_MAX],
                             bool stale, uint32_t now_ms) {
    usb_console_state_t *st = state_for(leg);
    memset(out, 0, KRABBY_USB_PACKET_MAX);
    out[0] = 1;
    out[1] = len > 1u ? in[1] : 0u;
    out[2] = len > 2u ? in[2] : 0u;
    unsigned result = LEG_CONFIG_RESULT_FORMAT;
    unsigned n = 0u;
    if (st == NULL || in == NULL || len < 6u || in[0] != 1u) {
        goto finish;
    }
    const unsigned op = in[2], arg = in[3], off = in[4], count = in[5];
    unsigned expected = 6u;
    if (op == KRABBY_USB_OP_SET) {
        expected += count;
    } else if (op == KRABBY_USB_OP_MOTOR) {
        expected += 3u;
    } else if (op == KRABBY_USB_OP_REBOOT_NOW) {
        expected += 4u;
    }
    if (expected > KRABBY_USB_PACKET_MAX || len < expected) {
        goto finish;
    }
    for (unsigned i = expected; i < len; i++) {
        if (in[i]) {
            goto finish;
        }
    }
    if (op != KRABBY_USB_OP_GET && op != KRABBY_USB_OP_SET && (off || count)) {
        goto finish;
    }
    if (op != KRABBY_USB_OP_SENSORS && op != KRABBY_USB_OP_GET && op != KRABBY_USB_OP_SET &&
        op != KRABBY_USB_OP_DEFAULTS && arg) {
        goto finish;
    }
    result = LEG_CONFIG_RESULT_OK;
    switch (op) {
        case KRABBY_USB_OP_VERSION:
            u32put(out + 5, KRABBY_USB_PROTOCOL);
            u32put(out + 9, LEG_CONFIG_SCHEMA);
            u32put(out + 13, KRABBY_USB_APP_BASE);
            u32put(out + 17, KRABBY_USB_CAPABILITIES);
            n = 16u;
            break;
        case KRABBY_USB_OP_UID: {
            uint32_t uid[3];
            if (!read_uid(leg, uid)) {
                result = LEG_CONFIG_RESULT_HARDWARE;
                break;
            }
            u32put(out + 5, uid[0]);
            u32put(out + 9, uid[1]);
            u32put(out + 13, uid[2]);
            n = 12u;
            break;
        }
        case KRABBY_USB_OP_STATUS:
            n = status_payload(leg, st, out + 5, now_ms);
            break;
        case KRABBY_USB_OP_SENSORS:
            if (arg > 3u) {
                result = LEG_CONFIG_RESULT_RANGE;
                break;
            }
            n = sensor_payload(leg, arg, out + 5);
            break;
        case KRABBY_USB_OP_GET:
        case KRABBY_USB_OP_SET: {
            const unsigned page_bytes = arg ? LEG_CONFIG_FIELDS * 4u : LEG_CONFIG_NODE_FIELDS * 4u;
            if (arg > 3u || off % 4u || !count || count % 4u || off >= page_bytes || count > page_bytes - off) {
                result = LEG_CONFIG_RESULT_RANGE;
                break;
            }
            if (op == KRABBY_USB_OP_GET) {
                memcpy(out + 5, (const uint8_t *)leg_config(leg)->f[arg] + off, count);
                n = count;
                break;
            }
            int32_t values[LEG_CONFIG_FIELDS];
            memcpy(values, in + 6, count);
            result = leg_config_set_fields(leg, arg, off / 4u, count / 4u, values);
            break;
        }
        case KRABBY_USB_OP_DEFAULTS:
            result = leg_config_request(leg, LEG_CONFIG_OP_DEFAULTS, arg, 0u, 0, NULL);
            break;
        case KRABBY_USB_OP_SAVE:
            /* Plan D5 SAVE rule: BUSY (7) while any applied duty is nonzero or a
             * calibration drive runs. */
            result = leg_config_request(leg, LEG_CONFIG_OP_SAVE, 0u, 0u, 0, NULL);
            break;
        case KRABBY_USB_OP_LOAD:
            result = leg_config_request(leg, LEG_CONFIG_OP_LOAD, 0u, 0u, 0, NULL);
            break;
        case KRABBY_USB_OP_ARM:
            result = safety_usb_arm(leg, now_ms);
            break;
        case KRABBY_USB_OP_DISARM:
            safety_usb_disarm(leg);
            break;
        case KRABBY_USB_OP_MOTOR: {
            int16_t duty[3] = {0, 0, 0};
            for (unsigned i = 0; i < 3u; i++) {
                if (in[6 + i] == 128u) {
                    result = LEG_CONFIG_RESULT_RANGE;
                    break;
                }
                duty[i] = to_raw((int8_t)in[6 + i]);
            }
            if (result) {
                break;
            }
            result = safety_usb_motor(leg, duty, stale, now_ms);
            break;
        }
        case KRABBY_USB_OP_REBOOT_ARM:
            /* Only the USB transport speaks this protocol, so Denny's same-transport rule
             * (reboot_transport) always holds. */
            st->reboot_authorized = true;
            st->reboot_deadline = now_ms + KRABBY_USB_REBOOT_WINDOW_MS;
            u32put(out + 5, KRABBY_USB_REBOOT_KEY);
            n = 4u;
            break;
        case KRABBY_USB_OP_REBOOT_NOW: {
            const bool allowed = st->reboot_authorized && !due(now_ms, st->reboot_deadline) &&
                                 u32get(in + 6) == KRABBY_USB_REBOOT_KEY;
            st->reboot_authorized = false;
            if (!allowed) {
                result = LEG_CONFIG_RESULT_REBOOT_AUTH;
                break;
            }
            /* Reboot first disarms and sleeps every driver (disarm(1)). The inhibit holds
             * them off until the reset: a CAN SET_DUTY would otherwise auto-resume (D2). */
            calibration_abort(leg);
            safety_disarm(leg);
            safety_inhibit_all(leg);
            emergency_stop(leg);
            st->reboot_at = now_ms + KRABBY_USB_REBOOT_DELAY_MS;
            st->reboot_pending = true;
            break;
        }
        default:
            result = LEG_CONFIG_RESULT_RANGE;
            break;
    }
finish:
    out[3] = (uint8_t)result;
    out[4] = (uint8_t)n;
    return 5u + n;
}

/* ---- App_USB (:828-918) ---- */

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

static const char k_node_syntax[] = "ERR node syntax; see docs/APPLICATION_PROTOCOL.md\r\n";

static unsigned app_usb(leg_t *leg, char *line, char *out, size_t size, uint32_t received_epoch,
                        uint32_t now_ms) {
    uint8_t request[KRABBY_USB_PACKET_MAX] = {1, 1, 0, 0, 0, 0};
    uint8_t response[KRABBY_USB_PACKET_MAX];
    unsigned count = 0u;
    if (!strncmp(line, "node ", 5)) {
        /* Denny's strtok(" \t") split, in place (newlib's strtok drags in malloc/printf). */
        char *tokens[8];
        unsigned total = 0u;
        bool extra = false;
        for (char *p = line + 5; *p != '\0';) {
            if (*p == ' ' || *p == '\t') {
                *p++ = '\0';
                continue;
            }
            if (total == 8u) {
                extra = true;
                break;
            }
            tokens[total++] = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') {
                p++;
            }
        }
        if (extra || total == 0u) {
            return text_reply(out, size, k_node_syntax);
        }
        static const struct {
            const char *name;
            uint8_t op, args;
        } commands[] = {{"uid", 14, 0},     {"version", 1, 0}, {"status", 2, 0}, {"sensors", 3, 1},
                        {"get", 4, 2},      {"page", 4, 1},    {"set", 5, 3},    {"defaults", 6, 1},
                        {"save", 7, 0},     {"load", 8, 0},    {"arm", 9, 0},    {"disarm", 10, 0},
                        {"motor", 11, 3}};
        unsigned c;
        for (c = 0; c < sizeof(commands) / sizeof(commands[0]); c++) {
            if (!strcmp(tokens[0], commands[c].name)) {
                break;
            }
        }
        if (c == sizeof(commands) / sizeof(commands[0]) || total != commands[c].args + 1u) {
            return text_reply(out, size, k_node_syntax);
        }
        int32_t v[3] = {0, 0, 0};
        for (unsigned i = 1; i < total; i++) {
            char *end;
            errno = 0;
            const long x = strtol(tokens[i], &end, 0);
            if (errno || !*tokens[i] || *end) {
                return text_reply(out, size, k_node_syntax);
            }
            v[i - 1u] = (int32_t)x;
        }
        request[2] = commands[c].op;
        count = 6u;
        if (request[2] == 3u || request[2] == 4u || request[2] == 5u || request[2] == 6u) {
            if (v[0] < 0 || v[0] > 255) {
                return text_reply(out, size, k_node_syntax);
            }
            request[3] = (uint8_t)v[0];
        }
        if (request[2] == 4u || request[2] == 5u) {
            if (total >= 3u && (v[1] < 0 || v[1] > (request[3] ? 13 : 11))) {
                return text_reply(out, size, k_node_syntax);
            }
            request[4] = (uint8_t)(v[1] * 4);
            request[5] = (uint8_t)(total == 2u ? (request[3] ? LEG_CONFIG_FIELDS * 4u : LEG_CONFIG_NODE_FIELDS * 4u)
                                               : 4u);
        }
        if (request[2] == 5u) {
            u32put(request + 6, (uint32_t)v[2]);
            count = 10u;
        }
        if (request[2] == 11u) {
            for (unsigned i = 0; i < 3u; i++) {
                if (v[i] < -127 || v[i] > 127) {
                    return text_reply(out, size, k_node_syntax);
                }
                request[6 + i] = (uint8_t)v[i];
            }
            count = 9u;
        }
    } else {
        if (strncmp(line, "app ", 4)) {
            return 0u;
        }
        const char *s = line + 4;
        while (*s) {
            while (*s == ' ') {
                s++;
            }
            if (!*s) {
                break;
            }
            if (count == KRABBY_USB_PACKET_MAX) {
                return text_reply(out, size, "ERR app packet too long\r\n");
            }
            const int hi = hex_nibble(s[0]);
            const int lo = s[1] ? hex_nibble(s[1]) : -1;
            if (hi < 0 || lo < 0) {
                return text_reply(out, size, "ERR app hex\r\n");
            }
            request[count++] = (uint8_t)(hi * 16 + lo);
            s += 2;
        }
    }
    const bool stale = received_epoch != safety_usb_epoch(leg);
    const unsigned len = usb_console_request(leg, request, count, response, stale, now_ms);
    static const char hex[] = "0123456789ABCDEF";
    text_t t = {out, size, 0u};
    put_str(&t, "APP ");
    for (unsigned i = 0; i < len && t.n + 4u < size; i++) {
        out[t.n++] = hex[response[i] >> 4];
        out[t.n++] = hex[response[i] & 15u];
    }
    put_str(&t, "\r\n");
    return (unsigned)t.n;
}

unsigned usb_console_line(leg_t *leg, char *line, char *out, size_t size, uint32_t line_epoch, uint32_t now_ms) {
    if (line == NULL || out == NULL || size == 0u) {
        return 0u;
    }
    /* usbd_cdc_if.c:458-466 (hello/status); led/can/tx belong to Denny's CAN bridge and
     * bring-up LED, which this image does not carry: they answer "ERR unknown command". */
    if (strcmp(line, "hello") == 0) {
        return text_reply(out, size, "Hello from Krabby v0.3 | merged leg app, krabby.dbc on CAN, schema 4\r\n");
    }
    if (strcmp(line, "status") == 0) {
        text_t t = {out, size, 0u};
        put_str(&t, "STM32G474RBT3 uptime=");
        put_u32(&t, now_ms);
        put_str(&t, " ms node=");
        put_u32(&t, read_node_switch(leg));
        put_str(&t, "\r\n");
        return (unsigned)t.n;
    }
    if (strncmp(line, "app ", 4) == 0 || strncmp(line, "node ", 5) == 0) {
        return app_usb(leg, line, out, size, line_epoch, now_ms);
    }
    return text_reply(out, size, "ERR unknown command\r\n");
}

/* ---- CDC_AppPoll line assembly (usbd_cdc_if.c:447-502) ---- */

unsigned usb_console_rx_byte(leg_t *leg, uint8_t ch, uint32_t ch_epoch, char *out, size_t size, uint32_t now_ms) {
    usb_console_state_t *st = state_for(leg);
    if (st == NULL) {
        return 0u;
    }
    if (ch == '\r' || ch == '\n') {
        if (st->discard) {
            st->discard = false;
            st->used = 0u;
            return 0u;
        }
        if (!st->used) {
            return 0u; /* Includes the LF half of CRLF. */
        }
        st->line[st->used] = '\0';
        st->used = 0u;
        return usb_console_line(leg, st->line, out, size, st->line_epoch, now_ms);
    }
    if (st->discard) {
        return 0u;
    }
    if (ch == 0u || st->used >= sizeof(st->line) - 1u) {
        st->used = 0u;
        st->discard = true;
        return text_reply(out, size, "ERR invalid or too long command\r\n");
    }
    if (!st->used) {
        st->line_epoch = ch_epoch;
    }
    st->line[st->used++] = (char)ch;
    return 0u;
}

void usb_console_rx_reset(leg_t *leg) {
    usb_console_state_t *st = state_for(leg);
    if (st != NULL) {
        st->used = 0u;
        st->discard = false;
    }
}

void usb_console_rx_overflow(leg_t *leg) {
    usb_console_state_t *st = state_for(leg);
    if (st != NULL) {
        st->used = 0u;
        st->discard = true; /* Never execute a command with missing bytes. */
        st->drops++;
    }
}

void usb_console_init(leg_t *leg) {
    usb_console_state_t *st = state_for(leg);
    if (st != NULL) {
        memset(st, 0, sizeof(*st));
    }
}

/* App_Poll (:755-758): the queued reboot, after the reply delay. */
void usb_console_tick(leg_t *leg, uint32_t now_ms) {
    usb_console_state_t *st = state_for(leg);
    if (st != NULL && st->reboot_pending && due(now_ms, st->reboot_at)) {
        st->reboot_pending = false;
        board_reboot(leg);
    }
}
