#include "app.h"
#include "board.h"
#include "board_pins.h"
#include "board_pins_stm32.h"
#include "stm32_bringup.h"

#include "krabby/version.h"

int main(void) {
    leg_t leg = {0};
    (void)KRABBY_LEG_FW_VERSION;
    (void)KRABBY_LEG_FW_GIT_SHA;
    stm32_hw_init();
    app_init(&leg, board_pins_stm32());
    /* SysTick checks the command timeout only from here on (Denny's App_Tick `initialized`). */
    board_pins_stm32_attach(&leg);
    for (;;) {
        const uint32_t now_ms = leg_now_ms(&leg);
        app_tick(&leg, now_ms);
        board_pins_stm32_poll(&leg);
    }
}