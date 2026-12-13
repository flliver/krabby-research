#pragma once

#include "board.h"

/* After app_init: the leg the USB console serves; starts the USB device (CDC). */
void board_usb_cdc_init(leg_t *leg);
/* Main loop: feed received bytes to core/usb_console.c and send its replies. */
void board_usb_cdc_poll(void);
