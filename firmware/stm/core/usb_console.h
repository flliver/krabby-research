#pragma once

/*
 * USB CDC console (plan D6), ported from uno-v0.3 App/Src/app_service.c (App_USB,
 * App_Request, status_payload, sensor_payload) and Src/usbd_cdc_if.c (CDC_AppPoll's line
 * assembly), mapped onto the merged firmware: configuration schema 4 in core/config.c with
 * the same result codes, STATUS from core/safety.c, SENSORS from the board's ADC snapshot,
 * the silicon UID and the two-stage reboot. Protocol: uno-v0.3 docs/APPLICATION_PROTOCOL.md,
 * so Denny's tools/krabby.py and GUIs work unchanged over USB.
 *
 * Text lines: `hello`, `status`, `node <cmd> ...` (Denny's human commands, each sent as one
 * request and answered `APP <hex>`), and `app <hex>` (the raw request, answered the same).
 * Motor commands go through core/safety.c's USB owner (ARM, hold-off, watchdog).
 *
 * Everything here runs from the main loop (the board's CDC poll and app_tick). The only
 * interrupt-side input is the per-byte ARM generation the board stamps in its USB RX
 * interrupt from safety_usb_epoch().
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "board.h"

#define KRABBY_USB_PROTOCOL 1u
#define KRABBY_USB_APP_BASE 0x08003000u /* plan D8 application base (VERSION reports it) */
/* VERSION capabilities: 0 config RAM, 1 sensors, 2 motor, 3 persistent config, 5 UID.
 * Bit 4 (Denny's 0x600 periodic telemetry) is not offered: CAN carries krabby.dbc only. */
#define KRABBY_USB_CAPABILITIES 0x2Fu
#define KRABBY_USB_REBOOT_KEY 0x4B524242u
#define KRABBY_USB_REBOOT_WINDOW_MS 500u
#define KRABBY_USB_REBOOT_DELAY_MS 30u /* replies leave before the reset */
#define KRABBY_USB_LINE_MAX 256u
#define KRABBY_USB_RESPONSE_MAX 320u
#define KRABBY_USB_PACKET_MAX 64u

/* Denny's opcodes. */
#define KRABBY_USB_OP_VERSION 1u
#define KRABBY_USB_OP_STATUS 2u
#define KRABBY_USB_OP_SENSORS 3u
#define KRABBY_USB_OP_GET 4u
#define KRABBY_USB_OP_SET 5u
#define KRABBY_USB_OP_DEFAULTS 6u
#define KRABBY_USB_OP_SAVE 7u
#define KRABBY_USB_OP_LOAD 8u
#define KRABBY_USB_OP_ARM 9u
#define KRABBY_USB_OP_DISARM 10u
#define KRABBY_USB_OP_MOTOR 11u
#define KRABBY_USB_OP_REBOOT_ARM 12u
#define KRABBY_USB_OP_REBOOT_NOW 13u
#define KRABBY_USB_OP_UID 14u

/* STATUS node_status bits (Denny's). */
#define KRABBY_USB_NODE_READY 0x01u
#define KRABBY_USB_NODE_NO_CONFIG 0x02u
#define KRABBY_USB_NODE_WATCHDOG_TIMEOUT 0x04u /* the USB watchdog fired; USB ARM clears it */
#define KRABBY_USB_NODE_ARMED 0x08u            /* USB armed */
#define KRABBY_USB_NODE_HARDWARE_INHIBIT 0x10u /* DAC/PWM error, fault latch or node invalid */
#define KRABBY_USB_NODE_SENSOR_ERROR 0x20u
#define KRABBY_USB_NODE_TRANSPORT_OVERFLOW 0x40u /* a USB RX overflow since boot */
/* STATUS motor_status bits (Denny's; bit 7 POT_STUCK is the merged addition). */
#define KRABBY_USB_MOTOR_READY 0x01u
#define KRABBY_USB_MOTOR_ACTIVE 0x02u
#define KRABBY_USB_MOTOR_LOWER 0x04u
#define KRABBY_USB_MOTOR_UPPER 0x08u
#define KRABBY_USB_MOTOR_DRIVER_FAULT 0x20u
#define KRABBY_USB_MOTOR_INHIBITED 0x40u
#define KRABBY_USB_MOTOR_POT_STUCK 0x80u

extern const uint32_t krabby_usb_reboot_window_ms;
extern const uint32_t krabby_usb_reboot_delay_ms;

void usb_console_init(leg_t *leg);
/* Reboot scheduling (REBOOT_NOW): app_tick calls this every tick. */
void usb_console_tick(leg_t *leg, uint32_t now_ms);

/* App_Request: one binary request (unpadded or zero-padded), response into out[64].
 * `stale`: the request started before the current USB ARM generation. Returns 5 + payload. */
unsigned usb_console_request(leg_t *leg, const uint8_t *in, unsigned len, uint8_t out[KRABBY_USB_PACKET_MAX],
                             bool stale, uint32_t now_ms);
/* One complete text line (no CR/LF; modified in place). Returns the response length in out. */
unsigned usb_console_line(leg_t *leg, char *line, char *out, size_t size, uint32_t line_epoch, uint32_t now_ms);

/* CDC_AppPoll's line assembly: feed one received byte with the ARM generation stamped at
 * receipt. Returns the response length when a line completes or is rejected, else 0. */
unsigned usb_console_rx_byte(leg_t *leg, uint8_t ch, uint32_t ch_epoch, char *out, size_t size, uint32_t now_ms);
/* New USB session (enumeration, DTR): drop any partial line. */
void usb_console_rx_reset(leg_t *leg);
/* RX overflow: drop the partial line and everything up to the next newline; counts a drop. */
void usb_console_rx_overflow(leg_t *leg);
