/*
 * On-board stall calibration (CALIBRATE_n, plan D5).
 *
 * Phases (calibration_tick):
 *   IDLE    --CALIBRATE joint 1..3, SET_DUTY stream live, this leg's slice all 0-->  EXTEND
 *   EXTEND  drive +KRABBY_CAL_DRIVE_POWER until the selected feedback stalls -> record max,
 *           then RETRACT
 *   RETRACT drive -KRABBY_CAL_DRIVE_POWER until it stalls -> record min, stop the drive,
 *           back to IDLE, then (outside the critical section) span check, store fields 7/8
 *           and SAVE, and send the end-of-calibration report (calibration.h).
 * Aborts (drive 0, back to IDLE, nothing written, no report):
 *   - a phase lasts KRABBY_CAL_PHASE_TIMEOUT_MS without a stall;
 *   - safety inhibits the drive: invalid sensor (pot >= 4095), POT_STUCK, fault latch,
 *     DAC error (the driver-fault stop latches in safety_tick, which aborts);
 *   - the SET_DUTY stream is not live (checked here; the timeout itself aborts from
 *     safety_check_timeout, possibly in SysTick);
 *   - a SET_DUTY with any nonzero duty for this leg (safety_on_set_duty);
 *   - a config SET or DEFAULTS (config.c).
 * The drive goes through safety's calibration path: it ignores travel limits but keeps
 * every inhibit, the stuck-pot check and output_reversed.
 *
 * Timeout supervision: calibration starts only while the host's SET_DUTY stream is live
 * (a valid SET_DUTY within watchdog_timeout, not since timed out or disarmed), so the D2
 * timer is already running when the drive starts; zero-duty keep-alives refresh it.
 * CALIBRATE itself does not refresh the timer: under D2 only a valid SET_DUTY does.
 */
#include "calibration.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "can_handler.h"
#include "config.h"
#include "critical.h"
#include "safety.h"

const uint32_t krabby_cal_stall_pot_counts = KRABBY_CAL_STALL_POT_COUNTS;
const uint32_t krabby_cal_stall_encoder_counts = KRABBY_CAL_STALL_ENCODER_COUNTS;
const uint32_t krabby_cal_stall_window_ms = KRABBY_CAL_STALL_WINDOW_MS;
const uint32_t krabby_cal_phase_timeout_ms = KRABBY_CAL_PHASE_TIMEOUT_MS;
const uint32_t krabby_cal_drive_power = KRABBY_CAL_DRIVE_POWER;
const uint32_t krabby_cal_min_span_pot_counts = KRABBY_CAL_MIN_SPAN_POT_COUNTS;
const uint32_t krabby_cal_min_span_encoder_counts = KRABBY_CAL_MIN_SPAN_ENCODER_COUNTS;

typedef enum {
    KRABBY_CAL_IDLE = 0,
    KRABBY_CAL_EXTEND,
    KRABBY_CAL_RETRACT,
} cal_phase_t;

/* phase/joint_id are volatile: the SysTick command timeout aborts calibration. Every
 * main-loop path that touches this state runs inside krabby_irq_save()/restore(). */
typedef struct {
    volatile cal_phase_t phase;
    volatile uint8_t joint_id;
    uint32_t phase_start_ms;
    int32_t stall_ref;         /* feedback when the stall window last restarted */
    uint32_t stall_since_ms;   /* when it restarted */
    int32_t extended_feedback; /* max end */
} cal_state_t;

static cal_state_t s_cal[6];

static cal_state_t *state_for(leg_t *leg) {
    if (leg == NULL || leg->leg_index >= 6u) {
        return NULL;
    }
    return &s_cal[leg->leg_index];
}

static int motor_index(uint8_t joint_id) {
    return (int)joint_id - 1;
}

static bool encoder_motor(leg_t *leg, int motor) {
    return leg_config_field(leg, (unsigned)motor + 1u, LEG_CFG_FEEDBACK_SOURCE) != 0;
}

static void start_phase(cal_state_t *st, leg_t *leg, int motor, cal_phase_t phase, uint32_t now_ms) {
    st->phase = phase;
    st->phase_start_ms = now_ms;
    st->stall_ref = safety_feedback(leg, motor);
    st->stall_since_ms = now_ms;
}

/* D5 stall: the selected feedback moved less than its threshold for the stall window. */
static bool stalled(cal_state_t *st, leg_t *leg, int motor, uint32_t now_ms) {
    const int32_t threshold = encoder_motor(leg, motor) ? KRABBY_CAL_STALL_ENCODER_COUNTS
                                                        : KRABBY_CAL_STALL_POT_COUNTS;
    const int32_t fb = safety_feedback(leg, motor);
    const int64_t delta = (int64_t)fb - (int64_t)st->stall_ref;
    if (delta >= threshold || delta <= -threshold) {
        st->stall_ref = fb;
        st->stall_since_ms = now_ms;
        return false;
    }
    return (uint32_t)(now_ms - st->stall_since_ms) >= KRABBY_CAL_STALL_WINDOW_MS;
}

/* A pot at or below the stuck threshold cannot be the extended (max) end: let the D4
 * stuck-pot check decide instead of recording it (its time is longer than the window). */
static bool extend_stall_suppressed(leg_t *leg, int motor) {
    return !encoder_motor(leg, motor) && read_pot(leg, motor) <= KRABBY_POT_STUCK_THRESHOLD_COUNTS;
}

static void stop_idle(leg_t *leg, cal_state_t *st, int motor) {
    st->phase = KRABBY_CAL_IDLE;
    if (motor >= 0) {
        safety_set_calibration_drive(leg, motor, 0);
    }
}

/* Drive the phase's direction; false if safety inhibits it (calibration must abort). */
static bool drive(leg_t *leg, int motor, int power) {
    safety_set_calibration_drive(leg, motor, power);
    return safety_applied(leg, motor) != 0;
}

static double clamp01(double value) {
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

void calibration_init(leg_t *leg) {
    cal_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    memset((void *)st, 0, sizeof(*st));
    krabby_irq_restore(mask);
}

void calibration_on_command(leg_t *leg, uint8_t joint_id) {
    cal_state_t *st = state_for(leg);
    if (st == NULL || joint_id < 1u || joint_id > 3u) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    /* D5: never start while this leg's slice commands a nonzero duty (one would abort it). */
    if (st->phase == KRABBY_CAL_IDLE && safety_cmd_live(leg) && safety_commands_zero(leg)) {
        st->joint_id = joint_id;
        /* same clock as calibration_tick (app_tick's now_ms) */
        start_phase(st, leg, motor_index(joint_id), KRABBY_CAL_EXTEND, safety_clock(leg));
    }
    krabby_irq_restore(mask);
}

void calibration_tick(leg_t *leg, uint32_t now_ms) {
    cal_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    bool finished = false;
    uint8_t joint_id = 0u;
    int32_t cal_min = 0;
    int32_t cal_max = 0;
    const uint32_t mask = krabby_irq_save();
    const int motor = motor_index(st->joint_id);
    if (st->phase == KRABBY_CAL_IDLE) {
        /* nothing */
    } else if (motor < 0 || motor > 2) {
        st->phase = KRABBY_CAL_IDLE;
    } else if (!safety_cmd_live(leg) || (uint32_t)(now_ms - st->phase_start_ms) >= KRABBY_CAL_PHASE_TIMEOUT_MS) {
        stop_idle(leg, st, motor);
    } else if (st->phase == KRABBY_CAL_EXTEND) {
        if (!drive(leg, motor, KRABBY_CAL_DRIVE_POWER)) {
            stop_idle(leg, st, motor);
        } else if (stalled(st, leg, motor, now_ms) && !extend_stall_suppressed(leg, motor)) {
            st->extended_feedback = safety_feedback(leg, motor);
            start_phase(st, leg, motor, KRABBY_CAL_RETRACT, now_ms);
            if (!drive(leg, motor, -KRABBY_CAL_DRIVE_POWER)) {
                stop_idle(leg, st, motor);
            }
        }
    } else if (st->phase == KRABBY_CAL_RETRACT) {
        if (!drive(leg, motor, -KRABBY_CAL_DRIVE_POWER)) {
            stop_idle(leg, st, motor);
        } else if (stalled(st, leg, motor, now_ms)) {
            cal_min = safety_feedback(leg, motor);
            cal_max = st->extended_feedback;
            joint_id = st->joint_id;
            stop_idle(leg, st, motor);
            finished = true;
        }
    } else {
        stop_idle(leg, st, motor);
    }
    krabby_irq_restore(mask);
    if (!finished) {
        return;
    }
    /* Flash work stays outside the critical section. */
    const int done_motor = motor_index(joint_id);
    const int64_t span64 = (int64_t)cal_max - (int64_t)cal_min;
    const int32_t span = span64 > INT32_MAX ? INT32_MAX : (span64 < INT32_MIN ? INT32_MIN : (int32_t)span64);
    const int64_t min_span = encoder_motor(leg, done_motor) ? KRABBY_CAL_MIN_SPAN_ENCODER_COUNTS
                                                            : KRABBY_CAL_MIN_SPAN_POT_COUNTS;
    unsigned result;
    if (span64 < min_span) {
        result = LEG_CONFIG_RESULT_RANGE;
    } else {
        /* SAVE rule (D5) inside: refused with BUSY unless every applied duty is 0. */
        result = leg_config_store_calibration(leg, done_motor, cal_min, cal_max);
    }
    can_handler_send_config_reply(leg, (uint8_t)KRABBY_CAL_REPORT_SEQ, (uint8_t)LEG_CONFIG_OP_SAVE, joint_id,
                                  (uint8_t)LEG_CFG_CALIBRATION_MIN, result, span);
}

bool calibration_joint_calibrating(leg_t *leg, uint8_t joint_id) {
    const cal_state_t *st = state_for(leg);
    if (st == NULL) {
        return false;
    }
    return st->phase != KRABBY_CAL_IDLE && st->joint_id == joint_id;
}

bool calibration_active(leg_t *leg) {
    const cal_state_t *st = state_for(leg);
    return st != NULL && st->phase != KRABBY_CAL_IDLE;
}

bool calibration_joint_calibrated(leg_t *leg, uint8_t joint_id) {
    if (leg == NULL || joint_id < 1u || joint_id > 3u) {
        return false;
    }
    const unsigned page = joint_id;
    return leg_config_field(leg, page, LEG_CFG_CALIBRATION_MIN) != LEG_CONFIG_DEFAULT_CAL_MIN ||
           leg_config_field(leg, page, LEG_CFG_CALIBRATION_MAX) != LEG_CONFIG_DEFAULT_CAL_MAX;
}

double calibration_joint_position(leg_t *leg, uint8_t joint_id) {
    if (!calibration_joint_calibrated(leg, joint_id)) {
        return (double)NAN;
    }
    const unsigned page = joint_id;
    const double lo = (double)leg_config_field(leg, page, LEG_CFG_CALIBRATION_MIN);
    const double hi = (double)leg_config_field(leg, page, LEG_CFG_CALIBRATION_MAX);
    if (hi <= lo) {
        return (double)NAN;
    }
    const double sample = (double)safety_feedback(leg, motor_index(joint_id));
    return clamp01((sample - lo) / (hi - lo));
}

bool calibration_blocks_duty(leg_t *leg, int motor) {
    const cal_state_t *st = state_for(leg);
    if (st == NULL || st->phase == KRABBY_CAL_IDLE) {
        return false;
    }
    return motor_index(st->joint_id) == motor;
}

void calibration_abort(leg_t *leg) {
    cal_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    if (st->phase != KRABBY_CAL_IDLE) {
        stop_idle(leg, st, motor_index(st->joint_id));
    }
    krabby_irq_restore(mask);
}
