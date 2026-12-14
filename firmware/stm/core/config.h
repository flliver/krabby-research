#pragma once

/*
 * Configuration schema 4, ported unchanged from uno-v0.3 (App/Src/app_service.c,
 * docs/APPLICATION_PROTOCOL.md, docs/config_schema.json). One change (plan D2):
 * watchdog_timeout 0 ("disabled") is invalid; the range is 1..255 (10 ms units).
 *
 * Page 0 is the node page (12 wire fields, stored as 14 with two zero pads);
 * pages 1..3 are motors 1..3 (14 fields). Flash image: 16-byte header
 * {magic, schema, size, CRC32} then the 224-byte dataset. Schema 2/3 images
 * (four 12-field pages, 192 bytes) migrate on decode without touching flash.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "board.h"

#define LEG_CONFIG_PAGES 4u
#define LEG_CONFIG_FIELDS 14u
#define LEG_CONFIG_NODE_FIELDS 12u
#define LEG_CONFIG_MAGIC 0x4B524346u
#define LEG_CONFIG_SCHEMA 4u
#define LEG_CONFIG_DATA_SIZE 224u
#define LEG_CONFIG_HEADER_SIZE 16u
#define LEG_CONFIG_IMAGE_SIZE (LEG_CONFIG_HEADER_SIZE + LEG_CONFIG_DATA_SIZE)
#define LEG_CONFIG_PAGE_ALL 255u

/* Compiled current_vref_mv default for every motor; each actuator's value is SET and SAVEd
 * per board (D3). Step-0b DATA (2026-12-13): the YH8 on M2 needs >= 200 mV to move and was
 * measured at 1000 mV; set that per board with SET + SAVE, the compiled default stays 100. */
#define LEG_CONFIG_DEFAULT_VREF_MV 100

/* Node page fields. */
#define LEG_CFG_WATCHDOG_MODE 0u
#define LEG_CFG_WATCHDOG_TIMEOUT 1u
#define LEG_CFG_TELEMETRY_MS 2u
#define LEG_CFG_BOARD_FILTER_SHIFT 3u
#define LEG_CFG_NTC_BETA 4u
#define LEG_CFG_NTC_NOMINAL_OHMS 5u
#define LEG_CFG_NTC_PULLUP_OHMS 6u
#define LEG_CFG_NTC_NOMINAL_MC 7u

/* Motor page fields. */
#define LEG_CFG_CONTROL_MODE 0u
#define LEG_CFG_FEEDBACK_SOURCE 1u
#define LEG_CFG_REPORT_MODE 2u
#define LEG_CFG_CURRENT_LIMIT_MODE 3u
#define LEG_CFG_CURRENT_VREF_MV 4u
#define LEG_CFG_LOWER_LIMIT 5u
#define LEG_CFG_UPPER_LIMIT 6u
#define LEG_CFG_CALIBRATION_MIN 7u
#define LEG_CFG_CALIBRATION_MAX 8u
#define LEG_CFG_ADC_FILTER_SHIFT 9u
#define LEG_CFG_SAFE_STATE 10u
#define LEG_CFG_TRAVEL_LIMITS 11u
#define LEG_CFG_OUTPUT_REVERSED 12u
#define LEG_CFG_NORMALIZED_LIMITS 13u

/* Compiled calibration endpoint defaults (motor fields 7/8). */
#define LEG_CONFIG_DEFAULT_CAL_MIN 0
#define LEG_CONFIG_DEFAULT_CAL_MAX 4095

/* CONFIG_REQUEST ops (krabby.dbc). */
#define LEG_CONFIG_OP_GET 1u
#define LEG_CONFIG_OP_SET 2u
#define LEG_CONFIG_OP_SAVE 3u
#define LEG_CONFIG_OP_LOAD 4u
#define LEG_CONFIG_OP_DEFAULTS 5u

/* Result codes: uno-v0.3 APPLICATION_PROTOCOL.md. */
#define LEG_CONFIG_RESULT_OK 0u
#define LEG_CONFIG_RESULT_FORMAT 1u
#define LEG_CONFIG_RESULT_RANGE 2u
#define LEG_CONFIG_RESULT_DISARMED 3u
#define LEG_CONFIG_RESULT_HARDWARE 4u
#define LEG_CONFIG_RESULT_NO_SAVED 5u
#define LEG_CONFIG_RESULT_REBOOT_AUTH 6u
#define LEG_CONFIG_RESULT_BUSY 7u

typedef struct {
    int32_t f[LEG_CONFIG_PAGES][LEG_CONFIG_FIELDS];
} leg_config_t;

/* Exported copy of the default so host tests read it instead of repeating the number. */
extern const int32_t leg_config_default_vref_mv;

/* ---- Pure functions (no leg state; host tests call them through ctypes). ---- */
uint32_t leg_config_crc32(const void *data, size_t size);
void leg_config_defaults(leg_config_t *cfg, unsigned page);
void leg_config_defaults_all(leg_config_t *cfg);
bool leg_config_valid(const leg_config_t *cfg);
bool leg_config_field_in_range(unsigned page, unsigned field);
/* Writes LEG_CONFIG_IMAGE_SIZE bytes; returns that size, or 0 if dst is too small. */
size_t leg_config_encode_image(const leg_config_t *cfg, uint8_t *dst, size_t size);
/* Schema 4, or schema 2/3 migrated; false (out untouched) unless the result is valid. */
bool leg_config_decode_image(const uint8_t *src, size_t size, leg_config_t *out);

/* ---- Per-leg runtime configuration. ---- */
/* Defaults, then the stored page if it decodes; programs the current limits. */
void leg_config_init(leg_t *leg);
const leg_config_t *leg_config(leg_t *leg);
int32_t leg_config_field(leg_t *leg, unsigned page, unsigned field);
bool leg_config_no_config(leg_t *leg);
uint16_t leg_config_dac_code(leg_t *leg, int motor);
/* SET `count` consecutive fields of one page: the whole prospective dataset must be valid
 * (else RANGE, nothing changes); then calibration abort, disarm and apply. */
unsigned leg_config_set_fields(leg_t *leg, unsigned page, unsigned first, unsigned count,
                               const int32_t *values);
/* One CONFIG_REQUEST (CAN, or a USB request mapped onto it). Returns a result code;
 * *value_out for the reply. */
unsigned leg_config_request(leg_t *leg, unsigned op, unsigned page, unsigned field, int32_t value,
                            int32_t *value_out);
/* End of calibration: set motor fields 7/8 in RAM, then SAVE under the SAVE rule.
 * Returns the SAVE result code, or RANGE if the endpoints are not a valid pair. */
unsigned leg_config_store_calibration(leg_t *leg, int motor, int32_t cal_min, int32_t cal_max);
