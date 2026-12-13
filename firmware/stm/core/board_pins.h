#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* The one reserved configuration flash page (0x0801F000..0x0801FFFF on the MCU). */
#define KRABBY_CONFIG_PAGE_BYTES 4096u

/* board_errors() flags: what the board itself detects (uno-v0.3 sensor_error / hw_error). */
#define KRABBY_BOARD_ERROR_SENSOR 0x01u /* ADC/encoder start failed, or the last ADC sample failed */
#define KRABBY_BOARD_ERROR_OUTPUT 0x02u /* the PWM timer would not start */
extern const uint32_t krabby_board_error_sensor;
extern const uint32_t krabby_board_error_output;

typedef struct board_pins board_pins_t;

/*
 * Hardware seam. Joints are wire-numbered 1..3. Core applies travel limits and
 * output_reversed before send_pwm, so `direction` here is the electrical PH level.
 */
struct board_pins {
    void (*init)(board_pins_t *self);
    uint8_t (*node_id)(board_pins_t *self);
    uint32_t (*now_ms)(board_pins_t *self);
    void (*send_pwm)(board_pins_t *self, int joint, bool direction, int power);
    /* What a zero-power joint does: true = brake (driver awake, PWM 0), false = Hi-Z (asleep). */
    void (*set_safe_state)(board_pins_t *self, int joint, bool brake);
    uint16_t (*read_pot)(board_pins_t *self, int joint);
    int32_t (*read_hall)(board_pins_t *self, int joint);
    /* Driver fault. The MCU reports nFAULT only for a driver that is awake and past its wake
     * delay (uno-v0.3 fault qualification); the sim reports its fault flag as set. */
    bool (*read_fault)(board_pins_t *self, int joint);
    void (*clear_fault)(board_pins_t *self, int joint);
    /* Read the first `size` bytes (<= KRABBY_CONFIG_PAGE_BYTES) of the configuration page. */
    bool (*config_read)(board_pins_t *self, uint8_t *dst, size_t size);
    /* Erase the page, then program `size` bytes (image header last). Core calls it Hi-Z. */
    bool (*config_write)(board_pins_t *self, const uint8_t *src, size_t size);
    /* Program the driver VREF (DAC, verified by readback); *dac_code gets the 12-bit code. */
    bool (*set_current_limit)(board_pins_t *self, int joint, int32_t vref_mv, uint16_t *dac_code);
    uint16_t (*read_current_ma)(board_pins_t *self, int joint);
    /* Every driver asleep (Hi-Z) and every PWM 0. */
    void (*emergency_stop)(board_pins_t *self);
    /* KRABBY_BOARD_ERROR_* flags; any of them keeps every motor off (Hi-Z). */
    uint8_t (*board_errors)(board_pins_t *self);
};

/* board/board_pins_stm32.c — MCU build */
board_pins_t *board_pins_stm32(void);

/* sim/board_pins_isaac.c — Isaac sim (host-stm); node_id 0..7 (0 and 7 = unprovisioned) */
board_pins_t *board_pins_isaac_create(uint8_t node_id);
