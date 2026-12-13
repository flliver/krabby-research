/*
 * USB CDC glue for the leg app (plan D6): the CDC class callbacks, the RX ring the USB
 * interrupt fills, and the main-loop poll that feeds core/usb_console.c and sends its
 * replies. Ported from uno-v0.3/Src/usbd_cdc_if.c (CDC_Init_FS :168-179, CDC_DeInit_FS
 * :185-193, CDC_Control_FS :202-274, CDC_Receive_FS :291-311, CDC_Transmit_FS :324-339,
 * CDC_TransmitCplt_FS :353-363, CDC_AppPoll :372-503). The USB device stack itself
 * (usb_device.c, usbd_conf.c, usbd_desc.c, the ST middleware and the PCD HAL) is compiled
 * unchanged from uno-v0.3 (cmake/cubemx_from_hw.cmake).
 *
 * Changes from Denny's: the parsing, request handling and line assembly live in core/ (host
 * tested); there is no CAN bridge (`can status`, `tx`, CAN_BridgeRead) and no LED console;
 * the poll drains every received byte until a reply is pending instead of one byte a call.
 *
 * Interrupt sharing (-Os): the USB interrupt (CDC_Receive_FS, CDC_Control_FS, CDC_Init_FS,
 * CDC_DeInit_FS, CDC_TransmitCplt_FS) writes the ring, its indices and the session flags;
 * all of them are volatile and the poll reads them with interrupts masked (Denny's
 * pattern). Each byte carries the ARM generation (core safety_usb_epoch) read at receipt.
 */
#include "usb_cdc_stm32.h"

#ifdef USE_HAL_DRIVER

#include <stdbool.h>
#include <string.h>

#include "critical.h"
#include "main.h"
#include "usb_console.h"
#include "safety.h"
#include "usb_device.h"
#include "usbd_cdc_if.h"

#define KRABBY_USB_RX_RING 512U

extern USBD_HandleTypeDef hUsbDeviceFS;

static volatile uint8_t s_rx_ring[KRABBY_USB_RX_RING];
static volatile uint32_t s_rx_epoch[KRABBY_USB_RX_RING];
static volatile uint16_t s_rx_head, s_rx_tail;
static volatile uint8_t s_rx_overflow;
static volatile uint8_t s_tx_active;
static volatile uint8_t s_dtr, s_greeting_pending;
static volatile uint32_t s_session;
static leg_t *volatile s_leg;
/* USB interrupt only (class requests). */
static uint8_t s_line_coding[7] = {0x00, 0xc2, 0x01, 0x00, 0, 0, 8};
/* One OUT packet; the stack fills it, CDC_Receive_FS copies it into the ring. */
static uint8_t s_rx_packet[CDC_DATA_FS_MAX_PACKET_SIZE];
/* The reply being sent; unchanged until the IN completion callback (main loop only). */
static char s_response[KRABBY_USB_RESPONSE_MAX];

static int8_t CDC_Init_FS(void);
static int8_t CDC_DeInit_FS(void);
static int8_t CDC_Control_FS(uint8_t cmd, uint8_t *pbuf, uint16_t length);
static int8_t CDC_Receive_FS(uint8_t *buf, uint32_t *len);
static int8_t CDC_TransmitCplt_FS(uint8_t *buf, uint32_t *len, uint8_t epnum);

USBD_CDC_ItfTypeDef USBD_Interface_fops_FS = {CDC_Init_FS, CDC_DeInit_FS, CDC_Control_FS, CDC_Receive_FS,
                                              CDC_TransmitCplt_FS};

static int8_t CDC_Init_FS(void) {
    s_rx_head = s_rx_tail = 0;
    s_rx_overflow = s_tx_active = s_dtr = s_greeting_pending = 0;
    ++s_session;
    USBD_CDC_SetTxBuffer(&hUsbDeviceFS, (uint8_t *)s_response, 0);
    USBD_CDC_SetRxBuffer(&hUsbDeviceFS, s_rx_packet);
    return USBD_OK;
}

static int8_t CDC_DeInit_FS(void) {
    s_rx_head = s_rx_tail = 0;
    s_rx_overflow = s_tx_active = s_dtr = s_greeting_pending = 0;
    ++s_session;
    return USBD_OK;
}

static int8_t CDC_Control_FS(uint8_t cmd, uint8_t *pbuf, uint16_t length) {
    switch (cmd) {
        case CDC_SET_LINE_CODING:
            if (length == sizeof(s_line_coding)) {
                memcpy(s_line_coding, pbuf, sizeof(s_line_coding));
            }
            break;
        case CDC_GET_LINE_CODING:
            memcpy(pbuf, s_line_coding, sizeof(s_line_coding));
            break;
        case CDC_SET_CONTROL_LINE_STATE: {
            /* For zero-length requests the middleware passes the setup request. */
            const USBD_SetupReqTypedef *req = (const USBD_SetupReqTypedef *)pbuf;
            const uint8_t new_dtr = (uint8_t)(req->wValue & 1U);
            if (new_dtr && !s_dtr) {
                s_greeting_pending = 1;
            }
            s_dtr = new_dtr;
            break;
        }
        default:
            break;
    }
    return USBD_OK;
}

/* Single producer (USB IRQ), single consumer (main). Never parse here. */
static int8_t CDC_Receive_FS(uint8_t *buf, uint32_t *len) {
    leg_t *leg = s_leg;
    const uint32_t epoch = leg != NULL ? safety_usb_epoch(leg) : 0U;
    for (uint32_t i = 0; i < *len; ++i) {
        const uint16_t next = (uint16_t)((s_rx_head + 1U) % KRABBY_USB_RX_RING);
        if (next == s_rx_tail) {
            s_rx_overflow = 1;
            break;
        }
        s_rx_ring[s_rx_head] = buf[i];
        s_rx_epoch[s_rx_head] = epoch;
        s_rx_head = next;
    }
    USBD_CDC_SetRxBuffer(&hUsbDeviceFS, &buf[0]);
    USBD_CDC_ReceivePacket(&hUsbDeviceFS);
    return USBD_OK;
}

uint8_t CDC_Transmit_FS(uint8_t *buf, uint16_t len) {
    USBD_CDC_HandleTypeDef *hcdc = (USBD_CDC_HandleTypeDef *)hUsbDeviceFS.pClassData;
    /* Caller must serialize against USB deinitialization (the poll does). */
    if (hUsbDeviceFS.dev_state != USBD_STATE_CONFIGURED || hcdc == NULL) {
        return USBD_FAIL;
    }
    if (hcdc->TxState != 0U) {
        return USBD_BUSY;
    }
    USBD_CDC_SetTxBuffer(&hUsbDeviceFS, buf, len);
    return USBD_CDC_TransmitPacket(&hUsbDeviceFS);
}

static int8_t CDC_TransmitCplt_FS(uint8_t *buf, uint32_t *len, uint8_t epnum) {
    (void)buf;
    (void)len;
    (void)epnum;
    s_tx_active = 0;
    return USBD_OK;
}

void board_usb_cdc_init(leg_t *leg) {
    s_leg = leg;
    MX_USB_Device_Init();
}

void board_usb_cdc_poll(void) {
    static uint16_t pending;
    static uint8_t submitted;
    static uint32_t seen_session;
    leg_t *leg = s_leg;
    if (leg == NULL) {
        return;
    }
    for (;;) {
        int ch = -1;
        uint32_t ch_epoch = 0U;
        const char *notice = NULL;
        bool overflow = false;
        const uint32_t primask = krabby_irq_save();
        if (seen_session != s_session) {
            seen_session = s_session;
            pending = submitted = 0U;
            usb_console_rx_reset(leg);
        }
        if (submitted && !s_tx_active) {
            pending = submitted = 0U;
        }
        if (pending) {
            if (!submitted) {
                s_tx_active = 1;
                if (CDC_Transmit_FS((uint8_t *)s_response, pending) == USBD_OK) {
                    submitted = 1U;
                } else {
                    s_tx_active = 0; /* Keep the response and retry next iteration. */
                }
            }
            krabby_irq_restore(primask);
            return;
        }
        if (hUsbDeviceFS.dev_state != USBD_STATE_CONFIGURED) {
            krabby_irq_restore(primask);
            return;
        }
        if (s_rx_overflow) {
            s_rx_overflow = 0;
            s_rx_tail = s_rx_head;
            overflow = true;
            notice = "ERR RX overflow; resend after newline\r\n";
        } else if (s_greeting_pending) {
            s_greeting_pending = 0;
            notice = "Krabby v0.3 USB CDC ready\r\n";
        } else if (s_rx_tail != s_rx_head) {
            ch = s_rx_ring[s_rx_tail];
            ch_epoch = s_rx_epoch[s_rx_tail];
            s_rx_tail = (uint16_t)((s_rx_tail + 1U) % KRABBY_USB_RX_RING);
        }
        krabby_irq_restore(primask);
        if (notice != NULL) {
            if (overflow) {
                usb_console_rx_overflow(leg); /* never execute a line with missing bytes */
            }
            const size_t n = strlen(notice);
            memcpy(s_response, notice, n);
            pending = (uint16_t)n;
            continue;
        }
        if (ch < 0) {
            return;
        }
        pending = (uint16_t)usb_console_rx_byte(leg, (uint8_t)ch, ch_epoch, s_response, sizeof(s_response),
                                                HAL_GetTick());
    }
}

#else /* host smoke build: no USB */

void board_usb_cdc_init(leg_t *leg) {
    (void)leg;
}

void board_usb_cdc_poll(void) {}

#endif
