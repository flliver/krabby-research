/*
 * board_pins_t for the v0.3 leg board (STM32G474RB, DRV8262 x3 in PH/EN, DAC7574 VREF).
 *
 * Thin hardware glue. Drive safety (timeout, limits, polarity, latches, SAVE rule) lives in
 * core/; this file ports the hardware parts of uno-v0.3 App/Src/app_service.c (Denny's
 * bench-tested image). Each function names the lines it came from so a reviewer can diff:
 *   - motor sequencing, brake vs Hi-Z, fault qualification:  motor_poll :620-700, safe_outputs :126-147
 *   - emergency sleep:                                       App_EmergencySleep :97-112
 *   - DAC7574 VREF with readback:                            dac_setup :228-247
 *   - ADC sampling + per-channel filter shift:               adc_sample :577-619
 *   - IPROPI current in mA:                                  sensor_payload :397-398
 *   - config page erase/program:                             save_config :258-297
 *   - node switch:                                           App/Src/board.c Board_GetNodeId
 *   - USB console ADC snapshot, UID, reboot (plan D6):       sensor_payload, App_Request :435-440, App_Poll :755-758
 *
 * Interrupt sharing (-Os): core's safety_check_timeout runs from SysTick and calls
 * set_safe_state/send_pwm here; the fault handlers and the XCP re-entry call
 * board_stm32_emergency_sleep. The fields they touch are volatile, and the main-loop motor
 * poll runs inside krabby_irq_save() (Denny's race guard, app_service.c:773-777), so a
 * SysTick stop can never be overwritten by a poll that read the old command.
 */
#include "board_pins.h"

#include "board.h"
#include "board_pins_stm32.h"

#include <limits.h>
#include <stddef.h>
#include <string.h>

#ifdef USE_HAL_DRIVER

#include "config.h"
#include "critical.h"
#include "hw_handles.h"
#include "main.h"
#include "safety.h"
#include "stm32_bringup.h"

#include <stdint.h>

#define KRABBY_STM_JOINTS 3U
/* Denny: 2 ms asleep before a new phase, 2 ms after wake before PWM or fault qualification. */
#define KRABBY_WAKE_MS 2U
/* ADC rank order (CubeMX MX_ADC1/2_Init, identical in uno-v0.3/Src/main.c and
 * board/stm32_cubemx_init.c): [0..2] ADC1 IN1..IN3 = M1..M3 IPROPI, [3] ADC1 IN6 = NTC,
 * [4] ADC2 IN3 = VBUS, [5..7] ADC2 IN4/IN5/IN11 = M1..M3 pot (PA7/PC4/PC5). */
#define KRABBY_ADC_IPROPI(m) (m)
#define KRABBY_ADC_POT(m) (5U + (m))
#define KRABBY_DAC_I2C_ADDR (0x4CU << 1)
#define KRABBY_DAC_I2C_TIMEOUT_MS 2U

typedef struct {
    /* Shared with SysTick (core's timeout -> set_safe_state/send_pwm) and the fault handlers. */
    volatile float applied_duty[KRABBY_STM_JOINTS]; /* electrical sign, -1..1 */
    volatile int16_t cmd_power[KRABBY_STM_JOINTS];  /* 0..1000 */
    volatile bool cmd_extend[KRABBY_STM_JOINTS];    /* PH level */
    volatile bool safe_brake[KRABBY_STM_JOINTS];    /* zero power: true brake, false Hi-Z */
    volatile uint8_t waiting[KRABBY_STM_JOINTS];    /* 1 asleep before phase, 2 waking */
    volatile uint32_t wake_at[KRABBY_STM_JOINTS];
    /* Sticky: a qualified nFAULT was seen (motor poll or read_fault). ORed into read_fault
     * so a pulse shorter than one main-loop pass still latches in core; cleared only by
     * clear_fault (core's config-write latch clear) or init. */
    volatile bool fault_seen[KRABBY_STM_JOINTS];
    /* Main loop only (the motor poll and core's main-loop calls). */
    uint8_t pwm_started;
    uint8_t node_id;
    uint8_t errors; /* KRABBY_BOARD_ERROR_* */
    uint8_t sensor_error;
    uint8_t sensor_init_error;
    int8_t phase[KRABBY_STM_JOINTS];
    uint16_t pot[KRABBY_STM_JOINTS];
    int32_t hall[KRABBY_STM_JOINTS];
    uint16_t enc_previous[KRABBY_STM_JOINTS];
    uint16_t raw_adc[KRABBY_ADC_CHANNELS];
    uint16_t filtered[KRABBY_ADC_CHANNELS];
    int32_t filter_acc[KRABBY_ADC_CHANNELS];
    uint32_t adc_samples;
    uint32_t adc_errors;
    uint32_t last_sample_ms;
} stm32_hw_state_t;

typedef struct {
    board_pins_t base; /* vtable; init() must never clear it */
    stm32_hw_state_t hw;
} stm32_hw_pins_t;

static stm32_hw_pins_t s_hw_pins;
static stm32_hw_state_t *const s_hw = &s_hw_pins.hw;

/* The leg SysTick supervises; set once after app_init (Denny's App_Tick `initialized`). */
static leg_t *volatile s_systick_leg;

static GPIO_TypeDef *const s_sleep_port[KRABBY_STM_JOINTS] = {GPIOB, GPIOB, GPIOB};
static const uint16_t s_sleep_pin[KRABBY_STM_JOINTS] = {M1_SLEEP_Pin, M2_SLEEP_Pin, M3_SLEEP_Pin};
static GPIO_TypeDef *const s_dir_port[KRABBY_STM_JOINTS] = {GPIOB, GPIOB, GPIOC};
static const uint16_t s_dir_pin[KRABBY_STM_JOINTS] = {M1_DIR_Pin, M2_DIR_Pin, M3_DIR_Pin};
static GPIO_TypeDef *const s_fault_port[KRABBY_STM_JOINTS] = {GPIOC, GPIOC, GPIOB};
static const uint16_t s_fault_pin[KRABBY_STM_JOINTS] = {M1_FAULT_Pin, M2_FAULT_Pin, M3_FAULT_Pin};
static TIM_HandleTypeDef *const s_enc_timer[KRABBY_STM_JOINTS] = {&htim2, &htim8, &htim5};
static const uint32_t s_pwm_ch[KRABBY_STM_JOINTS] = {TIM_CHANNEL_1, TIM_CHANNEL_2, TIM_CHANNEL_3};

static int stm32_joint_index(int joint) {
    const int idx = joint - 1;
    return (idx < 0 || idx >= (int)KRABBY_STM_JOINTS) ? -1 : idx;
}

static int krabby_due(uint32_t now, uint32_t when) {
    return (int32_t)(now - when) >= 0;
}

/* App/Src/board.c Board_GetNodeId: active-low switches, PC13 = 4, PB4 = 2, PB5 = 1 (the
 * OpenBLT bootloader, Bootloader/main.c, reads the same order). Raw 0..7, read live. */
uint8_t board_stm32_node_switch(void) {
    uint8_t id = 0U;
    if (HAL_GPIO_ReadPin(GPIOC, GPIO_PIN_13) == GPIO_PIN_RESET) {
        id |= 4U;
    }
    if (HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_4) == GPIO_PIN_RESET) {
        id |= 2U;
    }
    if (HAL_GPIO_ReadPin(GPIOB, GPIO_PIN_5) == GPIO_PIN_RESET) {
        id |= 1U;
    }
    return id;
}

/* App_EmergencySleep (app_service.c:97-112): register writes only, so it is safe from any
 * exception handler and from the CAN RX interrupt. Every driver asleep, indications off,
 * every compare 0, TIM1 main output off. */
void board_stm32_emergency_sleep(void) {
    GPIOB->BRR = M1_SLEEP_Pin | M2_SLEEP_Pin | M3_SLEEP_Pin;
    GPIOC->BRR = M1_LEFT_LED_CTRL_Pin | M1_RIGHT_LED_CTRL_Pin;
    GPIOA->BRR = M2_LEFT_LED_CTRL_Pin | M2_RIGHT_LED_CTRL_Pin;
    GPIOB->BRR = M3_LEFT_LED_CTRL_Pin;
    GPIOD->BRR = M3_RIGHT_LED_CTRL_Pin;
    TIM1->CCR1 = TIM1->CCR2 = TIM1->CCR3 = 0;
    CLEAR_BIT(TIM1->BDTR, TIM_BDTR_MOE);
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        s_hw->cmd_power[i] = 0;
        s_hw->applied_duty[i] = 0.0f;
        s_hw->waiting[i] = 0U;
        s_hw->safe_brake[i] = false; /* stay asleep until core sends a safe state again */
    }
}

void board_pins_stm32_attach(leg_t *leg) {
    s_systick_leg = leg;
}

/* SysTick, after HAL_IncTick (Denny's stm32g4xx_it.c runs App_Tick there). */
void board_stm32_systick(void) {
    leg_t *leg = s_systick_leg;
    if (leg != NULL) {
        (void)safety_check_timeout(leg, HAL_GetTick());
    }
}

static int krabby_read_nfault(unsigned motor) {
    return HAL_GPIO_ReadPin(s_fault_port[motor], s_fault_pin[motor]) == GPIO_PIN_RESET;
}

static int krabby_awake(unsigned motor) {
    return HAL_GPIO_ReadPin(s_sleep_port[motor], s_sleep_pin[motor]) == GPIO_PIN_SET;
}

/* Fault qualification (app_service.c:652-653): an awake driver past its wake delay
 * reporting nFAULT. Covers a driving motor and a zero-duty motor held awake in brake. */
static int krabby_fault_qualified(unsigned motor, uint32_t now) {
    return krabby_awake(motor) && (s_hw->waiting[motor] != 2U || krabby_due(now, s_hw->wake_at[motor])) &&
           krabby_read_nfault(motor);
}

static void krabby_sleep(unsigned motor) {
    HAL_GPIO_WritePin(s_sleep_port[motor], s_sleep_pin[motor], GPIO_PIN_RESET);
}

static void krabby_neutral(unsigned motor) {
    __HAL_TIM_SET_COMPARE(&htim1, s_pwm_ch[motor], 0U);
    s_hw->applied_duty[motor] = 0.0f;
}

/* pwm_enable (app_service.c:113-125), with safe_outputs' neutral latch (:133-134) first so
 * no driver can wake into a stale compare. */
static int krabby_pwm_enable(void) {
    if (s_hw->pwm_started) {
        return 1;
    }
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        __HAL_TIM_SET_COMPARE(&htim1, s_pwm_ch[i], 0U);
    }
    TIM1->EGR = TIM_EGR_UG;
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        if (HAL_TIM_PWM_Start(&htim1, s_pwm_ch[i]) != HAL_OK) {
            for (unsigned j = 0; j < KRABBY_STM_JOINTS; j++) {
                (void)HAL_TIM_PWM_Stop(&htim1, s_pwm_ch[j]);
            }
            return 0;
        }
    }
    s_hw->pwm_started = 1U;
    return 1;
}

/* safe_outputs' PWM stop (app_service.c:142-146), used once every driver is asleep. */
static void krabby_pwm_disable(void) {
    if (!s_hw->pwm_started) {
        return;
    }
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        (void)HAL_TIM_PWM_Stop(&htim1, s_pwm_ch[i]);
    }
    s_hw->pwm_started = 0U;
}

/* motor_poll (app_service.c:620-700) for the board's half: core has already applied limits,
 * inhibits and reversal, so the command here is the electrical PH level and power. */
static void krabby_motor_poll(uint32_t now) {
    /* Denny's race guard (app_service.c:773-777): SysTick cannot stop a motor between this
     * poll reading a command and writing its registers. */
    const uint32_t mask = krabby_irq_save();
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        if (krabby_fault_qualified(i, now)) {
            /* :652-656 / :690-693: a qualified driver fault stops the whole board. The
             * fault-seen bit keeps read_fault reporting it even if nFAULT releases first;
             * core latches FAULT_LATCHED on its next tick and puts every driver to sleep. */
            s_hw->fault_seen[i] = true;
            for (unsigned j = 0; j < KRABBY_STM_JOINTS; j++) {
                krabby_neutral(j);
            }
            krabby_irq_restore(mask);
            return;
        }
    }
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        const int power = (int)s_hw->cmd_power[i];
        const int8_t sign = s_hw->cmd_extend[i] ? 1 : -1;
        if (power == 0) {
            krabby_neutral(i);
            if (!s_hw->safe_brake[i]) {
                /* :643-645 Hi-Z */
                krabby_sleep(i);
                s_hw->waiting[i] = 0U;
                continue;
            }
            /* Brake: hold a just-slept driver asleep for its 2 ms first (fault-clear pulse). */
            if (s_hw->waiting[i] == 1U) {
                if (!krabby_due(now, s_hw->wake_at[i])) {
                    continue;
                }
                s_hw->waiting[i] = 0U;
            }
            if (!krabby_awake(i)) {
                /* :646-650 wake into brake; safe_outputs :135-138: PWM must run (EN low). */
                if (!krabby_pwm_enable()) {
                    s_hw->errors |= KRABBY_BOARD_ERROR_OUTPUT;
                    continue;
                }
                HAL_GPIO_WritePin(s_sleep_port[i], s_sleep_pin[i], GPIO_PIN_SET);
                s_hw->wake_at[i] = now + KRABBY_WAKE_MS;
                s_hw->waiting[i] = 2U;
            } else if (s_hw->waiting[i] == 2U && krabby_due(now, s_hw->wake_at[i])) {
                s_hw->waiting[i] = 0U; /* awake past the wake delay (no stale wake_at to wrap) */
            }
            continue;
        }
        /* :660-666 direction change while waking: back to sleep, restart the sequence. */
        if (s_hw->waiting[i] == 2U && s_hw->phase[i] != sign) {
            krabby_neutral(i);
            krabby_sleep(i);
            s_hw->waiting[i] = 1U;
            s_hw->wake_at[i] = now + KRABBY_WAKE_MS;
        }
        /* :667-676 asleep 2 ms, then set the phase and wake. */
        if (s_hw->waiting[i] == 1U) {
            if (!krabby_due(now, s_hw->wake_at[i])) {
                continue;
            }
            /* Denny starts PWM at ARM; here it starts before the first wake, EN held low. */
            if (!krabby_pwm_enable()) {
                s_hw->errors |= KRABBY_BOARD_ERROR_OUTPUT;
                continue;
            }
            HAL_GPIO_WritePin(s_dir_port[i], s_dir_pin[i], sign > 0 ? GPIO_PIN_SET : GPIO_PIN_RESET);
            s_hw->phase[i] = sign;
            HAL_GPIO_WritePin(s_sleep_port[i], s_sleep_pin[i], GPIO_PIN_SET);
            s_hw->wake_at[i] = now + KRABBY_WAKE_MS;
            s_hw->waiting[i] = 2U;
            continue;
        }
        /* :677-681 wake delay */
        if (s_hw->waiting[i] == 2U) {
            if (!krabby_due(now, s_hw->wake_at[i])) {
                continue;
            }
            s_hw->waiting[i] = 0U;
        }
        /* :682-689 wrong phase or asleep: neutral, sleep, start the sequence. */
        if (s_hw->phase[i] != sign || !krabby_awake(i)) {
            krabby_neutral(i);
            krabby_sleep(i);
            s_hw->wake_at[i] = now + KRABBY_WAKE_MS;
            s_hw->waiting[i] = 1U;
            continue;
        }
        /* :690-694 fault on the awake, phased driver: stop the whole board. */
        if (krabby_read_nfault(i)) {
            s_hw->fault_seen[i] = true;
            for (unsigned j = 0; j < KRABBY_STM_JOINTS; j++) {
                krabby_neutral(j);
            }
            krabby_irq_restore(mask);
            return;
        }
        if (!krabby_pwm_enable()) {
            s_hw->errors |= KRABBY_BOARD_ERROR_OUTPUT;
            krabby_neutral(i);
            continue;
        }
        /* :695-698, with Bruce's 0..1000 power scale. */
        const uint32_t compare = (uint32_t)power * (htim1.Init.Period + 1U) / 1000U;
        __HAL_TIM_SET_COMPARE(&htim1, s_pwm_ch[i], compare);
        s_hw->applied_duty[i] = (float)(sign * power) / 1000.0f;
    }
    krabby_irq_restore(mask);
}

/* adc_sample (app_service.c:577-619). Filter shift per channel as Denny uses it: IPROPI and
 * pot channels take their motor's adc_filter_shift (motor field 9), NTC and VBUS the node's
 * board_filter_shift (node field 3). leg NULL (the boot sample) seeds the filter. */
static void krabby_adc_sample(leg_t *leg) {
    ADC_HandleTypeDef *adc[2] = {&hadc1, &hadc2};
    uint16_t snapshot[KRABBY_ADC_CHANNELS];
    int good = 1;
    for (unsigned a = 0; a < 2U; a++) {
        if (HAL_ADC_Start(adc[a]) != HAL_OK) {
            good = 0;
            break;
        }
        for (unsigned rank = 0; rank < 4U; rank++) {
            /* Short bounded conversion burst; interrupts stay enabled. */
            uint32_t spins = 20000U;
            while (!__HAL_ADC_GET_FLAG(adc[a], ADC_FLAG_EOC) && --spins) {
            }
            if (!spins || __HAL_ADC_GET_FLAG(adc[a], ADC_FLAG_OVR)) {
                good = 0;
                break;
            }
            snapshot[a * 4U + rank] = (uint16_t)HAL_ADC_GetValue(adc[a]);
        }
        (void)HAL_ADC_Stop(adc[a]);
        if (!good) {
            break;
        }
    }
    if (!good) {
        s_hw->adc_errors++;
        s_hw->sensor_error = 1U;
        return;
    }
    memcpy(s_hw->raw_adc, snapshot, sizeof(snapshot));
    for (unsigned i = 0; i < KRABBY_ADC_CHANNELS; i++) {
        const unsigned motor = i < 3U ? i : (i >= 5U ? i - 5U : 3U);
        int32_t shift = motor < 3U ? leg_config_field(leg, motor + 1U, LEG_CFG_ADC_FILTER_SHIFT)
                                   : leg_config_field(leg, 0U, LEG_CFG_BOARD_FILTER_SHIFT);
        if (shift < 0 || shift > 8) { /* config validation holds 0..8; never shift by garbage */
            shift = 8;
        }
        const int32_t target = (int32_t)snapshot[i] * 256;
        if (s_hw->adc_samples == 0U) {
            s_hw->filter_acc[i] = target;
        } else {
            s_hw->filter_acc[i] += (target - s_hw->filter_acc[i]) / (1 << shift);
        }
        s_hw->filtered[i] = (uint16_t)((s_hw->filter_acc[i] + 128) / 256);
    }
    s_hw->adc_samples++;
    s_hw->sensor_error = s_hw->sensor_init_error;
    for (unsigned m = 0; m < KRABBY_STM_JOINTS; m++) {
        s_hw->pot[m] = s_hw->filtered[KRABBY_ADC_POT(m)];
    }
}

/* App_Poll's encoder block (app_service.c:762-770): 16-bit delta extended to int32, M2 inverted. */
static void krabby_encoder_poll(void) {
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        const uint16_t current = (uint16_t)__HAL_TIM_GET_COUNTER(s_enc_timer[i]);
        const int32_t delta = (int16_t)(uint16_t)(current - s_hw->enc_previous[i]);
        s_hw->enc_previous[i] = current;
        const int64_t next = (int64_t)s_hw->hall[i] + (i == 1U ? -delta : delta);
        s_hw->hall[i] = (next < INT32_MIN) ? INT32_MIN : (next > INT32_MAX) ? INT32_MAX : (int32_t)next;
    }
}

/* App_Init (app_service.c:730-752) minus config/DAC, which core does next (leg_config_init).
 * Init failures report SENSOR_ERROR (never drive) instead of halting, so CAN keeps working. */
static void stm32_init(board_pins_t *self) {
    (void)self;
    board_stm32_emergency_sleep();
    const uint32_t mask = krabby_irq_save();
    memset((void *)s_hw, 0, sizeof(*s_hw));
    krabby_irq_restore(mask);
    /* Raw switch 0..7; core treats 0 and 7 as unprovisioned (plan D8). */
    s_hw->node_id = board_stm32_node_switch();
    s_hw->sensor_error = (HAL_ADCEx_Calibration_Start(&hadc1, ADC_SINGLE_ENDED) != HAL_OK ||
                      HAL_ADCEx_Calibration_Start(&hadc2, ADC_SINGLE_ENDED) != HAL_OK)
                         ? 1U
                         : 0U;
    for (unsigned i = 0; i < KRABBY_STM_JOINTS; i++) {
        if (HAL_TIM_Encoder_Start(s_enc_timer[i], TIM_CHANNEL_ALL) != HAL_OK) {
            s_hw->sensor_error = 1U;
        }
        s_hw->enc_previous[i] = (uint16_t)__HAL_TIM_GET_COUNTER(s_enc_timer[i]);
    }
    s_hw->sensor_init_error = s_hw->sensor_error;
    krabby_adc_sample(NULL);
    s_hw->last_sample_ms = HAL_GetTick();
}

static uint8_t stm32_node_id(board_pins_t *self) {
    (void)self;
    return s_hw->node_id;
}

static uint32_t stm32_now_ms(board_pins_t *self) {
    (void)self;
    return HAL_GetTick();
}

/* May run from SysTick (core's timeout). A zero command takes effect here at once, as
 * Denny's SysTick disarm does (safe_outputs): compare 0, and Hi-Z sleeps immediately. A
 * brake wake and every nonzero drive wait for the main-loop poll's sequencing. */
static void stm32_send_pwm(board_pins_t *self, int joint, bool direction, int power) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (idx < 0) {
        return;
    }
    if (power < 0) {
        power = 0;
    }
    if (power > 1000) {
        power = 1000;
    }
    const uint32_t mask = krabby_irq_save();
    s_hw->cmd_extend[idx] = direction;
    s_hw->cmd_power[idx] = (int16_t)power;
    if (power == 0) {
        krabby_neutral((unsigned)idx);
        if (!s_hw->safe_brake[idx]) {
            krabby_sleep((unsigned)idx);
            s_hw->waiting[idx] = 0U;
        }
    }
    krabby_irq_restore(mask);
}

/* Core calls this just before send_pwm, possibly from SysTick. */
static void stm32_set_safe_state(board_pins_t *self, int joint, bool brake) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (idx < 0) {
        return;
    }
    s_hw->safe_brake[idx] = brake;
}

static uint16_t stm32_read_pot(board_pins_t *self, int joint) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    return idx < 0 ? 0U : s_hw->pot[idx];
}

static int32_t stm32_read_hall(board_pins_t *self, int joint) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    return idx < 0 ? 0 : s_hw->hall[idx];
}

static bool stm32_read_fault(board_pins_t *self, int joint) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (idx < 0) {
        return false;
    }
    const uint32_t mask = krabby_irq_save();
    if (krabby_fault_qualified((unsigned)idx, HAL_GetTick()) != 0) {
        s_hw->fault_seen[idx] = true;
    }
    const bool fault = s_hw->fault_seen[idx];
    krabby_irq_restore(mask);
    return fault;
}

/* Core's config-write latch clear (every motor, after its disarm). Forget the fault-seen
 * bit and keep the driver asleep: the sleep is the DRV8262 fault reset. The poll holds it
 * asleep 2 ms more before it wakes again (brake or drive), like a reversal; a fault that
 * persists is qualified again past the wake delay and re-latches. */
static void stm32_clear_fault(board_pins_t *self, int joint) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (idx < 0) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    s_hw->fault_seen[idx] = false;
    krabby_neutral((unsigned)idx);
    krabby_sleep((unsigned)idx);
    s_hw->wake_at[idx] = HAL_GetTick() + KRABBY_WAKE_MS;
    s_hw->waiting[idx] = 1U;
    krabby_irq_restore(mask);
}

static bool stm32_config_read(board_pins_t *self, uint8_t *dst, size_t size) {
    (void)self;
    if (dst == NULL || size > KRABBY_CONFIG_PAGE_BYTES) {
        return false;
    }
    memcpy(dst, (const void *)KRABBY_CONFIG_BASE, size);
    return true;
}

/* save_config (app_service.c:258-297): erase page 31, program the payload, then the
 * identifying header last, with interrupts masked; then reset the flash caches. */
static bool stm32_config_write(board_pins_t *self, const uint8_t *src, size_t size) {
    (void)self;
    if (src == NULL || size < LEG_CONFIG_HEADER_SIZE || size > KRABBY_CONFIG_PAGE_BYTES) {
        return false;
    }
    /* D8: page 31 is the 4 KiB page at 0x0801F000 only with DBANK=0. With DBANK=1 it would
     * be a 2 KiB page inside the application, so refuse rather than erase it. */
    if (READ_BIT(FLASH->OPTR, FLASH_OPTR_DBANK) != 0U) {
        return false;
    }
    /* D5: Hi-Z during the erase (core has already disarmed; this does not rely on it). */
    const uint32_t stop_mask = krabby_irq_save();
    board_stm32_emergency_sleep();
    krabby_pwm_disable();
    krabby_irq_restore(stop_mask);

    uint32_t error = 0;
    FLASH_EraseInitTypeDef erase = {0};
    erase.TypeErase = FLASH_TYPEERASE_PAGES;
    erase.Banks = FLASH_BANK_1;
    erase.Page = 31;
    erase.NbPages = 1;
    if (HAL_FLASH_Unlock() != HAL_OK) {
        return false;
    }
    /* A stale SR error flag would make the erase's FLASH_WaitForLastOperation fail first. */
    __HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_SR_ERRORS);
    const uint32_t primask = __get_PRIMASK();
    __disable_irq();
    HAL_StatusTypeDef status = HAL_FLASHEx_Erase(&erase, &error);
    /* Program payload first, identifying header last; pad the last doubleword with 0xFF. */
    for (size_t offset = LEG_CONFIG_HEADER_SIZE; offset < size && status == HAL_OK; offset += 8U) {
        uint64_t word = UINT64_MAX;
        memcpy(&word, src + offset, (size - offset) < 8U ? (size - offset) : 8U);
        status = HAL_FLASH_Program(FLASH_TYPEPROGRAM_DOUBLEWORD, KRABBY_CONFIG_BASE + offset, word);
    }
    for (size_t offset = 0; offset < LEG_CONFIG_HEADER_SIZE && status == HAL_OK; offset += 8U) {
        uint64_t word;
        memcpy(&word, src + offset, 8U);
        status = HAL_FLASH_Program(FLASH_TYPEPROGRAM_DOUBLEWORD, KRABBY_CONFIG_BASE + offset, word);
    }
    HAL_FLASH_Lock();
    __HAL_FLASH_INSTRUCTION_CACHE_DISABLE();
    __HAL_FLASH_INSTRUCTION_CACHE_RESET();
    __HAL_FLASH_INSTRUCTION_CACHE_ENABLE();
    __HAL_FLASH_DATA_CACHE_DISABLE();
    __HAL_FLASH_DATA_CACHE_RESET();
    __HAL_FLASH_DATA_CACHE_ENABLE();
    __set_PRIMASK(primask);
    /* Core reads the page back and decodes it (Denny's stored_valid check). */
    return status == HAL_OK;
}

/* dac_setup (app_service.c:228-247) for one channel: DAC VDD 3.3 V, VREF attenuated by
 * 100k/(100k+1k); write with selected-channel update, then read it back. Any I2C error or a
 * readback mismatch returns false, so core sets hw_error and never drives. */
static bool stm32_set_current_limit(board_pins_t *self, int joint, int32_t vref_mv, uint16_t *dac_code) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (dac_code != NULL) {
        *dac_code = 0U;
    }
    if (idx < 0 || dac_code == NULL || vref_mv < 0 || vref_mv > 3300) {
        return false;
    }
    const unsigned i = (unsigned)idx;
    const uint32_t code = ((uint32_t)vref_mv * 4096U * 101U + 165000U) / (3300U * 100U);
    if (code > 4095U) {
        return false;
    }
    uint8_t bytes[3] = {(uint8_t)(0x10U | (i << 1)), (uint8_t)(code >> 4), (uint8_t)(code << 4)};
    if (HAL_I2C_Master_Transmit(&hi2c1, KRABBY_DAC_I2C_ADDR, bytes, 3, KRABBY_DAC_I2C_TIMEOUT_MS) != HAL_OK) {
        return false;
    }
    uint8_t readback[2];
    /* HAL memory read emits control byte plus repeated START, per TI read sequence. */
    if (HAL_I2C_Mem_Read(&hi2c1, KRABBY_DAC_I2C_ADDR, (uint16_t)(i << 1), I2C_MEMADD_SIZE_8BIT, readback, 2,
                         KRABBY_DAC_I2C_TIMEOUT_MS) != HAL_OK ||
        ((((unsigned)readback[0] << 4) | ((unsigned)readback[1] >> 4)) != code)) {
        return false;
    }
    *dac_code = (uint16_t)code;
    return true;
}

/* sensor_payload (app_service.c:397-398): 1.43k IPROPI resistor (R59/R60/R61) and the
 * DRV8262's nominal 212 uA/A mirror, on the filtered IPROPI ADC. Nominal, not calibrated:
 * mA = ADC * 3300 * 1e6 / (4095 * 1430 * 212); full scale 4095 -> 10885 mA. */
static uint16_t stm32_read_current_ma(board_pins_t *self, int joint) {
    (void)self;
    const int idx = stm32_joint_index(joint);
    if (idx < 0) {
        return 0U;
    }
    const uint64_t adc = s_hw->filtered[KRABBY_ADC_IPROPI((unsigned)idx)];
    return (uint16_t)(adc * 3300U * 1000000U / (4095ULL * 1430U * 212U));
}

/* Core's emergency stop (before a config SAVE erase): App_EmergencySleep plus safe_outputs'
 * PWM stop (Denny's save_config disarm(1)), so a later brake or drive restarts the timer. */
static void stm32_emergency_stop(board_pins_t *self) {
    (void)self;
    const uint32_t mask = krabby_irq_save();
    board_stm32_emergency_sleep();
    krabby_pwm_disable();
    krabby_irq_restore(mask);
}

static uint8_t stm32_board_errors(board_pins_t *self) {
    (void)self;
    return (uint8_t)(s_hw->errors | (s_hw->sensor_error ? KRABBY_BOARD_ERROR_SENSOR : 0U));
}

/* USB SENSORS/STATUS (sensor_payload :364-400, status_payload :359-360): the latest raw and
 * filtered ADC channels and the sample counters. Main loop only, like adc_sample. */
static bool stm32_read_adc(board_pins_t *self, board_adc_snapshot_t *out) {
    (void)self;
    memcpy(out->raw, s_hw->raw_adc, sizeof(out->raw));
    memcpy(out->filtered, s_hw->filtered, sizeof(out->filtered));
    out->samples = s_hw->adc_samples;
    out->errors = s_hw->adc_errors;
    return true;
}

/* App_Request op 14 (:435-440): factory 96-bit silicon identifier. */
static bool stm32_read_uid(board_pins_t *self, uint32_t uid[3]) {
    (void)self;
    uid[0] = HAL_GetUIDw0();
    uid[1] = HAL_GetUIDw1();
    uid[2] = HAL_GetUIDw2();
    return true;
}

/* App_Poll (:755-758): every driver asleep, then reset. */
static void stm32_reboot(board_pins_t *self) {
    (void)self;
    board_stm32_emergency_sleep();
    NVIC_SystemReset();
}

void board_pins_stm32_poll(leg_t *leg) {
    const uint32_t now = HAL_GetTick();
    if (now != s_hw->last_sample_ms) {
        s_hw->last_sample_ms = now;
        krabby_adc_sample(leg);
        krabby_encoder_poll();
    }
    krabby_motor_poll(now);
}

board_pins_t *board_pins_stm32(void) {
    board_pins_t *base = &s_hw_pins.base;
    base->init = stm32_init;
    base->node_id = stm32_node_id;
    base->now_ms = stm32_now_ms;
    base->send_pwm = stm32_send_pwm;
    base->read_pot = stm32_read_pot;
    base->read_hall = stm32_read_hall;
    base->read_fault = stm32_read_fault;
    base->clear_fault = stm32_clear_fault;
    base->set_safe_state = stm32_set_safe_state;
    base->config_read = stm32_config_read;
    base->config_write = stm32_config_write;
    base->set_current_limit = stm32_set_current_limit;
    base->read_current_ma = stm32_read_current_ma;
    base->emergency_stop = stm32_emergency_stop;
    base->board_errors = stm32_board_errors;
    base->read_adc = stm32_read_adc;
    base->read_uid = stm32_read_uid;
    base->reboot = stm32_reboot;
    return base;
}

float read_applied_duty(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins != &s_hw_pins.base || motor < 0 || motor >= (int)KRABBY_STM_JOINTS) {
        return 0.0f;
    }
    return s_hw->applied_duty[motor];
}

#else /* host smoke */

typedef struct {
    board_pins_t base;
    float applied_duty[3];
} stm32_pins_t;

static stm32_pins_t s_stm32_pins;

static void stm32_init(board_pins_t *self) {
    (void)self;
}

static uint8_t stm32_node_id(board_pins_t *self) {
    (void)self;
    return 1u;
}

static uint32_t stm32_now_ms(board_pins_t *self) {
    (void)self;
    return 0u;
}

static void stm32_send_pwm(board_pins_t *self, int joint, bool direction, int power) {
    stm32_pins_t *pins = (stm32_pins_t *)self;
    if (joint < 1 || joint > 3) {
        return;
    }
    float signed_duty = (float)power / 1000.0f;
    if (!direction) {
        signed_duty = -signed_duty;
    }
    pins->applied_duty[joint - 1] = signed_duty;
}

static uint16_t stm32_read_pot(board_pins_t *self, int joint) {
    (void)self;
    (void)joint;
    return 0;
}

static int32_t stm32_read_hall(board_pins_t *self, int joint) {
    (void)self;
    (void)joint;
    return 0;
}

static bool stm32_read_fault(board_pins_t *self, int joint) {
    (void)self;
    (void)joint;
    return false;
}

static void stm32_clear_fault(board_pins_t *self, int joint) {
    (void)self;
    (void)joint;
}

/* Host smoke link only: no hardware behind these. */
static void stm32_set_safe_state(board_pins_t *self, int joint, bool brake) {
    (void)self;
    (void)joint;
    (void)brake;
}

static bool stm32_config_read(board_pins_t *self, uint8_t *dst, size_t size) {
    (void)self;
    (void)dst;
    (void)size;
    return false;
}

static bool stm32_config_write(board_pins_t *self, const uint8_t *src, size_t size) {
    (void)self;
    (void)src;
    (void)size;
    return false;
}

static bool stm32_set_current_limit(board_pins_t *self, int joint, int32_t vref_mv, uint16_t *dac_code) {
    (void)self;
    (void)joint;
    (void)vref_mv;
    if (dac_code != NULL) {
        *dac_code = 0U;
    }
    return false;
}

static uint16_t stm32_read_current_ma(board_pins_t *self, int joint) {
    (void)self;
    (void)joint;
    return 0U;
}

static void stm32_emergency_stop(board_pins_t *self) {
    stm32_pins_t *pins = (stm32_pins_t *)self;
    for (unsigned i = 0; i < 3U; i++) {
        pins->applied_duty[i] = 0.0f;
    }
}

static uint8_t stm32_board_errors(board_pins_t *self) {
    (void)self;
    return 0u;
}

void board_pins_stm32_poll(leg_t *leg) {
    (void)leg;
}

void board_pins_stm32_attach(leg_t *leg) {
    (void)leg;
}

board_pins_t *board_pins_stm32(void) {
    stm32_pins_t *pins = &s_stm32_pins;
    pins->base.init = stm32_init;
    pins->base.node_id = stm32_node_id;
    pins->base.now_ms = stm32_now_ms;
    pins->base.send_pwm = stm32_send_pwm;
    pins->base.read_pot = stm32_read_pot;
    pins->base.read_hall = stm32_read_hall;
    pins->base.read_fault = stm32_read_fault;
    pins->base.clear_fault = stm32_clear_fault;
    pins->base.set_safe_state = stm32_set_safe_state;
    pins->base.config_read = stm32_config_read;
    pins->base.config_write = stm32_config_write;
    pins->base.set_current_limit = stm32_set_current_limit;
    pins->base.read_current_ma = stm32_read_current_ma;
    pins->base.emergency_stop = stm32_emergency_stop;
    pins->base.board_errors = stm32_board_errors;
    return &pins->base;
}

float read_applied_duty(leg_t *leg, int motor) {
    if (leg == NULL || leg->pins == NULL || motor < 0 || motor > 2) {
        return 0.0f;
    }
    const stm32_pins_t *pins = (const stm32_pins_t *)leg->pins;
    return pins->applied_duty[motor];
}

#endif
