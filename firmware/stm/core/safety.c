/*
 * Drive safety: command timeout, travel limits + polarity, pot-0 rule, stuck-pot
 * latch, fault latch and node-invalid. See safety.h. Ported from uno-v0.3
 * App/Src/app_service.c (App_Tick, motor_poll, motor_status, limit_feedback).
 */
#include "safety.h"

#include <stddef.h>
#include <string.h>

#include "calibration.h"
#include "config.h"
#include "critical.h"
#include "krabby/board_ids.h"

const uint32_t krabby_pot_stuck_threshold_counts = KRABBY_POT_STUCK_THRESHOLD_COUNTS;
const uint32_t krabby_pot_stuck_time_ms = KRABBY_POT_STUCK_TIME_MS;
const uint32_t krabby_usb_can_holdoff_ms = KRABBY_USB_CAN_HOLDOFF_MS;

/*
 * Fields marked volatile are shared with interrupt context (SysTick runs
 * safety_check_timeout, which reads the timestamps, commands and latches and
 * writes the outputs; it also aborts a calibration drive; the USB RX interrupt
 * reads usb_epoch). The stuck-pot fields are touched only from the main loop.
 */
typedef struct {
    volatile int16_t command[3];     /* current owner's command (SET_DUTY slice or USB MOTOR) */
    volatile int16_t applied[3];     /* logical duty last sent (after limits/inhibits) */
    volatile uint32_t clock_ms;      /* core clock: now_ms of the current app_tick */
    volatile uint32_t last_cmd_ms;   /* clock_ms of the last valid SET_DUTY */
    volatile bool cmd_live;          /* CAN owns: a SET_DUTY arrived since boot / timeout / disarm */
    volatile bool set_duty_seen;     /* any SET_DUTY since boot (last_cmd_ms is meaningful) */
    volatile bool usb_armed;         /* USB owns (D6); never together with cmd_live */
    volatile bool usb_timed_out;     /* Denny's timed_out: the USB watchdog fired; ARM clears */
    volatile uint32_t usb_last_ms;   /* USB ARM or last accepted USB MOTOR */
    volatile uint32_t usb_epoch;     /* Denny's command_epoch */
    volatile bool cmd_timeout;       /* STATUS CMD_TIMEOUT */
    volatile bool idle_configured;   /* zero duty uses the configured safe state, else Hi-Z */
    volatile bool fault_latched;     /* STATUS FAULT_LATCHED */
    volatile bool hw_error;          /* current-limit DAC failed to program or verify */
    volatile bool sensor_latched;    /* STATUS SENSOR_ERROR: the board reported a sensor error */
    volatile bool cal_active[3];
    volatile int16_t cal_drive[3];
    volatile bool brake[3];          /* zero-duty policy last sent: brake (driver awake) */
    volatile bool reboot_pending;    /* USB REBOOT_NOW accepted: nothing drives until the reset */
    bool pot_stuck[3];
    bool stuck_timing[3];
    uint32_t stuck_since_ms[3];
} safety_state_t;

/* Six legs plus one slot for an unprovisioned node (leg_index 6). */
static safety_state_t s_safety[KRABBY_LEG_COUNT + 1u];

static safety_state_t *state_for(leg_t *leg) {
    if (leg == NULL || leg->leg_index > KRABBY_LEG_COUNT) {
        return NULL;
    }
    return &s_safety[leg->leg_index];
}

static const int32_t *motor_cfg(leg_t *leg, int motor) {
    const leg_config_t *cfg = leg_config(leg);
    return cfg == NULL ? NULL : cfg->f[motor + 1];
}

static int16_t clamp_duty(int32_t raw) {
    if (raw > KRABBY_DUTY_FULL_SCALE) {
        return KRABBY_DUTY_FULL_SCALE;
    }
    if (raw < -KRABBY_DUTY_FULL_SCALE) {
        return -KRABBY_DUTY_FULL_SCALE;
    }
    return (int16_t)raw;
}

bool safety_node_invalid(leg_t *leg) {
    return leg == NULL || leg->leg_index >= KRABBY_LEG_COUNT;
}

static bool pot_motor(const int32_t *mc) {
    return mc == NULL || mc[LEG_CFG_FEEDBACK_SOURCE] == 0;
}

int32_t safety_feedback(leg_t *leg, int motor) {
    const int32_t *mc = motor_cfg(leg, motor);
    return pot_motor(mc) ? (int32_t)read_pot(leg, motor) : read_hall(leg, motor);
}

/* Denny: keep normalization unsaturated for limits. Config validity guarantees max > min. */
static int64_t limit_feedback(leg_t *leg, int motor, const int32_t *mc) {
    const int64_t fb = safety_feedback(leg, motor);
    if (!mc[LEG_CFG_NORMALIZED_LIMITS]) {
        return fb;
    }
    const int64_t lo = mc[LEG_CFG_CALIBRATION_MIN];
    const int64_t hi = mc[LEG_CFG_CALIBRATION_MAX];
    return (fb - lo) * 65535 / (hi - lo);
}

/* Pot-0 rule (D4): with limits on, pot 0 counts as at or below the lower limit. */
static bool at_lower(leg_t *leg, int motor, const int32_t *mc) {
    if (pot_motor(mc) && read_pot(leg, motor) == 0u) {
        return true;
    }
    return limit_feedback(leg, motor, mc) <= mc[LEG_CFG_LOWER_LIMIT];
}

static bool at_upper(leg_t *leg, int motor, const int32_t *mc) {
    return limit_feedback(leg, motor, mc) >= mc[LEG_CFG_UPPER_LIMIT];
}

static bool sensor_invalid(leg_t *leg, int motor, const int32_t *mc) {
    return pot_motor(mc) && read_pot(leg, motor) >= KRABBY_POT_INVALID_COUNTS;
}

static int16_t desired(const safety_state_t *st, int motor) {
    if (st->cal_active[motor]) {
        return st->cal_drive[motor];
    }
    return (st->cmd_live || st->usb_armed) ? st->command[motor] : 0;
}

/* Denny's disarm() for the USB owner (app_service.c:148-155): new ARM generation, commands
 * 0. The caller re-applies the outputs. */
static void usb_release(safety_state_t *st) {
    if (st->usb_armed) {
        st->usb_armed = false;
        for (int motor = 0; motor < 3; motor++) {
            st->command[motor] = 0;
        }
    }
    st->usb_epoch++;
}

/* Board errors with the sensor error latched: once the board reports it, it stays until reset
 * or a config write (safety_on_config_applied), like the fault latch. Safe from SysTick. */
static uint8_t board_errors(leg_t *leg, safety_state_t *st) {
    const uint8_t errors = read_board_errors(leg);
    if ((errors & KRABBY_BOARD_ERROR_SENSOR) != 0u) {
        st->sensor_latched = true;
    }
    return (uint8_t)(errors | (st->sensor_latched ? KRABBY_BOARD_ERROR_SENSOR : 0u));
}

/* D6 hold-off: a SET_DUTY arrived less than KRABBY_USB_CAN_HOLDOFF_MS ago. */
static bool can_holdoff(const safety_state_t *st, uint32_t now_ms) {
    return st->set_duty_seen && (uint32_t)(now_ms - st->last_cmd_ms) < KRABBY_USB_CAN_HOLDOFF_MS;
}

/* Logical duty after inhibits and travel limits (Denny's motor_poll order: limits on the
 * logical command first; the caller applies output_reversed afterwards). */
static int16_t evaluate(leg_t *leg, safety_state_t *st, int motor) {
    const int32_t *mc = motor_cfg(leg, motor);
    const int16_t value = desired(st, motor);
    if (value == 0 || mc == NULL || safety_node_invalid(leg) || st->reboot_pending || st->fault_latched ||
        st->hw_error || st->pot_stuck[motor] || board_errors(leg, st) != 0u) {
        return 0;
    }
    if (st->cal_active[motor]) {
        /* D5: the calibration drive ignores travel limits but keeps the invalid-sensor inhibit. */
        return sensor_invalid(leg, motor, mc) ? 0 : value;
    }
    if (mc[LEG_CFG_TRAVEL_LIMITS]) {
        if (sensor_invalid(leg, motor, mc) || (value < 0 && at_lower(leg, motor, mc)) ||
            (value > 0 && at_upper(leg, motor, mc))) {
            return 0;
        }
    }
    return value;
}

/* Send one motor's logical duty: reversal on the electrical PH, and its zero-duty policy. */
static void drive(leg_t *leg, safety_state_t *st, int motor, int16_t value) {
    const int32_t *mc = motor_cfg(leg, motor);
    st->applied[motor] = value;
    const bool reversed = mc != NULL && mc[LEG_CFG_OUTPUT_REVERSED];
    const int electrical = reversed ? -(int)value : (int)value;
    /* uno-v0.3 safe_outputs: no brake on a hardware or sensor error (forced Hi-Z). A pending
     * reboot keeps every driver asleep too (Denny's disarm(1) before the reset). */
    const bool brake = mc != NULL && st->idle_configured && mc[LEG_CFG_SAFE_STATE] == 0 &&
                       !st->reboot_pending && !st->fault_latched && !st->hw_error &&
                       !safety_node_invalid(leg) && board_errors(leg, st) == 0u;
    st->brake[motor] = brake;
    set_safe_state(leg, motor, brake);
    send_pwm(leg, motor, electrical >= 0, electrical < 0 ? -electrical : electrical);
}

static void apply_all(leg_t *leg, safety_state_t *st) {
    for (int motor = 0; motor < 3; motor++) {
        drive(leg, st, motor, evaluate(leg, st, motor));
    }
}

void safety_init(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    memset((void *)st, 0, sizeof(*st));
    /* Boot: off and Hi-Z until the first SET_DUTY. */
    for (int motor = 0; motor < 3; motor++) {
        drive(leg, st, motor, 0);
    }
    krabby_irq_restore(mask);
}

void safety_set_clock(leg_t *leg, uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st != NULL) {
        st->clock_ms = now_ms;
    }
}

uint32_t safety_clock(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st == NULL ? 0u : st->clock_ms;
}

void safety_on_set_duty(leg_t *leg, const int16_t duty[3], uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || duty == NULL || safety_node_invalid(leg)) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    /* D6: any SET_DUTY disarms USB; CAN takes over from here. */
    if (st->usb_armed) {
        usb_release(st);
    }
    /* Timer refresh and commands publish together, so SysTick never expires in between. */
    st->last_cmd_ms = now_ms;
    st->set_duty_seen = true;
    st->cmd_live = true;
    st->cmd_timeout = false;
    st->idle_configured = true;
    /* D5: any nonzero duty in this leg's slice aborts a calibration; zero-duty keep-alives
     * only refresh the timer. The calibrating joint's duty in the aborting frame is dropped. */
    bool all_zero = true;
    for (int motor = 0; motor < 3; motor++) {
        if (clamp_duty(duty[motor]) != 0) {
            all_zero = false;
        }
    }
    int cal_motor = -1;
    if (!all_zero) {
        for (int motor = 0; motor < 3; motor++) {
            if (calibration_blocks_duty(leg, motor)) {
                cal_motor = motor;
            }
        }
        if (cal_motor >= 0) {
            calibration_abort(leg);
        }
    }
    for (int motor = 0; motor < 3; motor++) {
        st->command[motor] = motor == cal_motor ? 0 : clamp_duty(duty[motor]);
    }
    /* The fault latch is sticky: no SET_DUTY clears it, zero-duty keep-alives included
     * (only reset or a config write does, in safety_on_config_applied). */
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

bool safety_check_timeout(leg_t *leg, uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return false;
    }
    bool fired = false;
    const uint32_t mask = krabby_irq_save();
    const uint32_t timeout_ms = (uint32_t)leg_config_field(leg, 0u, LEG_CFG_WATCHDOG_TIMEOUT) * 10u;
    if (st->cmd_live && (uint32_t)(now_ms - st->last_cmd_ms) >= timeout_ms) {
        st->cmd_live = false;
        st->cmd_timeout = true;
        st->idle_configured = true;
        for (int motor = 0; motor < 3; motor++) {
            st->command[motor] = 0;
        }
        calibration_abort(leg);
        for (int motor = 0; motor < 3; motor++) {
            drive(leg, st, motor, 0);
        }
        fired = true;
    }
    /* Denny's App_Tick (app_service.c:156-162) for the USB owner: timed_out, disarm(0). */
    if (st->usb_armed && (uint32_t)(now_ms - st->usb_last_ms) >= timeout_ms) {
        usb_release(st);
        st->usb_timed_out = true;
        st->idle_configured = true;
        for (int motor = 0; motor < 3; motor++) {
            drive(leg, st, motor, 0);
        }
        fired = true;
    }
    krabby_irq_restore(mask);
    return fired;
}

static void latch_fault(leg_t *leg, safety_state_t *st) {
    st->fault_latched = true;
    calibration_abort(leg);
    /* Denny's motor_poll: a driver fault disarms (USB needs a fresh ARM, refused while latched). */
    if (st->usb_armed) {
        usb_release(st);
    }
}

/* D4: pot motors only, limits on or off, calibration included. */
static void stuck_pot_check(leg_t *leg, safety_state_t *st, int motor, uint32_t now_ms) {
    const int32_t *mc = motor_cfg(leg, motor);
    if (!pot_motor(mc)) {
        st->pot_stuck[motor] = false;
        st->stuck_timing[motor] = false;
        return;
    }
    const uint16_t pot = read_pot(leg, motor);
    if (st->pot_stuck[motor]) {
        if (pot > KRABBY_POT_STUCK_THRESHOLD_COUNTS) {
            st->pot_stuck[motor] = false;
        }
        st->stuck_timing[motor] = false;
        return;
    }
    if (st->applied[motor] > 0 && pot <= KRABBY_POT_STUCK_THRESHOLD_COUNTS) {
        if (!st->stuck_timing[motor]) {
            st->stuck_timing[motor] = true;
            st->stuck_since_ms[motor] = now_ms;
        } else if ((uint32_t)(now_ms - st->stuck_since_ms[motor]) >= KRABBY_POT_STUCK_TIME_MS) {
            st->pot_stuck[motor] = true;
            st->stuck_timing[motor] = false;
        }
    } else {
        st->stuck_timing[motor] = false;
    }
}

void safety_tick(leg_t *leg, uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    (void)safety_check_timeout(leg, now_ms);
    /* Denny's race guard: evaluation and output writes are atomic w.r.t. SysTick. */
    const uint32_t mask = krabby_irq_save();
    /* Every tick, so a one-sample board sensor error latches even with every motor idle. */
    (void)board_errors(leg, st);
    if (!safety_node_invalid(leg)) {
        /* uno-v0.3 motor_poll (app_service.c:652-656, 690-693): a fault on a driver that is
         * awake counts, whether it is driving or held awake at zero duty in brake. An asleep
         * (Hi-Z) idle driver's fault does not latch. */
        for (int motor = 0; motor < 3; motor++) {
            if (!st->fault_latched && read_fault(leg, motor) &&
                (st->applied[motor] != 0 || desired(st, motor) != 0 || st->brake[motor])) {
                latch_fault(leg, st);
            }
        }
        for (int motor = 0; motor < 3; motor++) {
            stuck_pot_check(leg, st, motor, now_ms);
        }
    }
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

void safety_set_calibration_drive(leg_t *leg, int motor, int power) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || motor < 0 || motor > 2) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    st->cal_drive[motor] = clamp_duty(power);
    st->cal_active[motor] = power != 0;
    drive(leg, st, motor, evaluate(leg, st, motor));
    krabby_irq_restore(mask);
}

void safety_disarm(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    usb_release(st);
    st->cmd_live = false;
    st->idle_configured = false;
    for (int motor = 0; motor < 3; motor++) {
        st->command[motor] = 0;
    }
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

void safety_on_config_applied(leg_t *leg, bool hardware_ok) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    st->hw_error = !hardware_ok;
    /* The only fault-latch clear: reset (app_init applies the config) or a config write
     * (SET, DEFAULTS, LOAD). The caller has disarmed, so every driver is asleep (Hi-Z), and
     * that sleep is the DRV8262 fault reset; clear_fault drops the board's fault-seen record.
     * A driver fault that persists re-latches on the next drive (or brake wake), once the
     * driver is awake again. CAN drives again on its next SET_DUTY, USB needs a new ARM. */
    st->fault_latched = false;
    /* The sensor-error latch clears here too; a board still reporting it re-latches at once. */
    st->sensor_latched = false;
    for (int motor = 0; motor < 3; motor++) {
        clear_fault(leg, motor);
        st->pot_stuck[motor] = false;
        st->stuck_timing[motor] = false;
    }
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

bool safety_save_allowed(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return false;
    }
    if (calibration_active(leg)) {
        return false;
    }
    for (int motor = 0; motor < 3; motor++) {
        if (st->applied[motor] != 0 || st->cal_active[motor]) {
            return false;
        }
    }
    return true;
}

bool safety_cmd_live(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->cmd_live;
}

bool safety_commands_zero(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return false;
    }
    for (int motor = 0; motor < 3; motor++) {
        if (st->command[motor] != 0) {
            return false;
        }
    }
    return true;
}

void safety_inhibit_all(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    st->reboot_pending = true;
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

bool safety_cmd_timeout(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->cmd_timeout;
}

bool safety_fault_latched(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->fault_latched;
}

bool safety_hw_error(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->hw_error;
}

uint8_t safety_board_errors(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return read_board_errors(leg);
    }
    const uint32_t mask = krabby_irq_save();
    const uint8_t errors = board_errors(leg, st);
    krabby_irq_restore(mask);
    return errors;
}

bool safety_pot_stuck(leg_t *leg, int motor) {
    safety_state_t *st = state_for(leg);
    return st != NULL && motor >= 0 && motor < 3 && st->pot_stuck[motor];
}

int16_t safety_applied(leg_t *leg, int motor) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || motor < 0 || motor > 2) {
        return 0;
    }
    return st->applied[motor];
}

uint8_t safety_motor_flags(leg_t *leg, int motor) {
    safety_state_t *st = state_for(leg);
    const int32_t *mc = motor_cfg(leg, motor);
    if (st == NULL || mc == NULL || motor < 0 || motor > 2) {
        return 0u;
    }
    uint8_t flags = 0u;
    if (st->applied[motor] != 0) {
        flags |= KRABBY_MOTOR_FLAG_ACTIVE;
    }
    if (mc[LEG_CFG_TRAVEL_LIMITS]) {
        if (at_lower(leg, motor, mc)) {
            flags |= KRABBY_MOTOR_FLAG_LOWER;
        }
        if (at_upper(leg, motor, mc)) {
            flags |= KRABBY_MOTOR_FLAG_UPPER;
        }
    }
    if (safety_node_invalid(leg) || st->fault_latched || st->hw_error || st->pot_stuck[motor] ||
        board_errors(leg, st) != 0u || (desired(st, motor) != 0 && st->applied[motor] == 0)) {
        flags |= KRABBY_MOTOR_FLAG_INHIBITED;
    }
    if (read_fault(leg, motor)) {
        flags |= KRABBY_MOTOR_FLAG_DRIVER_FAULT;
    }
    if (st->pot_stuck[motor]) {
        flags |= KRABBY_MOTOR_FLAG_POT_STUCK;
    }
    return flags;
}

int16_t safety_command(leg_t *leg, int motor) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || motor < 0 || motor > 2 || !(st->cmd_live || st->usb_armed)) {
        return 0;
    }
    return st->command[motor];
}

/* ---- USB drive owner (D6) ---- */

/* App_Request op 9 ARM (app_service.c:494-517). Denny re-runs dac_setup and refuses on
 * hw_error/sensor_error; here the DAC result of the last config apply (hw_error) and the
 * board errors stand in, plus the merged refusals: node invalid, the fault latch and the
 * SET_DUTY hold-off. ARM alone stays Hi-Z (idle_configured false) until a MOTOR arrives. */
unsigned safety_usb_arm(leg_t *leg, uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || safety_node_invalid(leg)) {
        return LEG_CONFIG_RESULT_HARDWARE;
    }
    unsigned result = LEG_CONFIG_RESULT_OK;
    const uint32_t mask = krabby_irq_save();
    if (can_holdoff(st, now_ms)) {
        result = LEG_CONFIG_RESULT_BUSY;
    } else if (st->fault_latched || st->hw_error || board_errors(leg, st) != 0u) {
        result = LEG_CONFIG_RESULT_HARDWARE;
    } else {
        calibration_abort(leg);
        usb_release(st);
        /* One owner: the CAN stream (if any) ends here without a CMD_TIMEOUT, so the CAN
         * command timeout can never zero the USB-armed drive. */
        st->cmd_live = false;
        for (int motor = 0; motor < 3; motor++) {
            st->command[motor] = 0;
        }
        st->idle_configured = false;
        /* Publish the ARM boundary atomically (app_service.c:506-516). */
        st->usb_timed_out = false;
        st->usb_last_ms = now_ms;
        st->usb_armed = true;
        apply_all(leg, st);
    }
    krabby_irq_restore(mask);
    return result;
}

/* App_Request op 11 MOTOR (app_service.c:521-547): validation and timer refresh are atomic
 * with respect to SysTick. Denny's fresh_command becomes idle_configured: a zero command
 * then follows the configured safe state. */
unsigned safety_usb_motor(leg_t *leg, const int16_t duty[3], bool stale, uint32_t now_ms) {
    safety_state_t *st = state_for(leg);
    if (st == NULL || duty == NULL) {
        return LEG_CONFIG_RESULT_DISARMED;
    }
    unsigned result = LEG_CONFIG_RESULT_OK;
    const uint32_t mask = krabby_irq_save();
    if (!st->usb_armed || stale || safety_node_invalid(leg)) {
        result = LEG_CONFIG_RESULT_DISARMED;
    } else if (can_holdoff(st, now_ms)) {
        result = LEG_CONFIG_RESULT_BUSY;
    } else {
        st->usb_last_ms = now_ms;
        st->idle_configured = true;
        for (int motor = 0; motor < 3; motor++) {
            st->command[motor] = clamp_duty(duty[motor]);
        }
        apply_all(leg, st);
    }
    krabby_irq_restore(mask);
    return result;
}

/* App_Request op 10 DISARM (app_service.c:518-520, disarm(0)): safe policy, not forced Hi-Z. */
void safety_usb_disarm(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    if (st->usb_armed) {
        st->idle_configured = true;
    }
    usb_release(st);
    apply_all(leg, st);
    krabby_irq_restore(mask);
}

bool safety_usb_armed(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->usb_armed;
}

bool safety_usb_timed_out(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st != NULL && st->usb_timed_out;
}

uint32_t safety_usb_epoch(leg_t *leg) {
    safety_state_t *st = state_for(leg);
    return st == NULL ? 0u : st->usb_epoch;
}
