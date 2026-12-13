/*
 * On-board stall calibration (CALIBRATE_n). Step 3 of the v03merge plan: the
 * endpoints now live in config motor fields 7/8 (calibration_min/max, in the
 * selected feedback units) and are SAVEd under the SAVE rule; the drive goes
 * through safety (stuck-pot, invalid-sensor inhibit, fault latch, polarity).
 * The stall detector and phase logic are Bruce's, unchanged; step 4 reworks them.
 */
#include "calibration.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "config.h"
#include "critical.h"
#include "safety.h"

#define KRABBY_CAL_EXTEND_POWER 600
#define KRABBY_CAL_RETRACT_POWER 600
#define KRABBY_CAL_STALL_QUIET_MS 250u
#define KRABBY_CAL_STALL_TIMEOUT_MS 10000u

typedef enum {
    KRABBY_CAL_IDLE = 0,
    KRABBY_CAL_EXTEND,
    KRABBY_CAL_RETRACT,
    KRABBY_CAL_SAVE,
} cal_phase_t;

/* phase/joint_id are volatile: the SysTick command timeout aborts calibration. The
 * main-loop paths that change them run inside krabby_irq_save()/restore(). */
typedef struct {
    volatile cal_phase_t phase;
    volatile uint8_t joint_id;
    uint32_t phase_start_ms;
    int32_t stall_last_hall;
    uint32_t stall_quiet_since_ms;
    int32_t extended_feedback;
    int32_t retracted_feedback;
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

static void reset_stall_watch(cal_state_t *st, leg_t *leg, int motor, uint32_t now_ms) {
    st->stall_last_hall = read_hall(leg, motor);
    st->stall_quiet_since_ms = now_ms;
}

static bool hall_stalled(leg_t *leg, int motor, cal_state_t *st, uint32_t now_ms) {
    const int32_t hall = read_hall(leg, motor);
    const int32_t delta = hall - st->stall_last_hall;
    const int32_t abs_delta = delta < 0 ? -delta : delta;
    if (abs_delta > KRABBY_CAL_STALL_ENCODER_COUNTS) {
        st->stall_last_hall = hall;
        st->stall_quiet_since_ms = now_ms;
        return false;
    }
    return (now_ms - st->stall_quiet_since_ms) >= KRABBY_CAL_STALL_QUIET_MS;
}

static void cal_finish_idle(leg_t *leg, cal_state_t *st, int motor) {
    st->phase = KRABBY_CAL_IDLE;
    safety_set_calibration_drive(leg, motor, 0);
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
    if (st == NULL || joint_id < 2u || joint_id > 3u) {
        return;
    }
    const uint32_t mask = krabby_irq_save();
    if (st->phase == KRABBY_CAL_IDLE) {
        const int motor = motor_index(joint_id);
        const uint32_t now_ms = safety_clock(leg); /* same clock as calibration_tick */
        st->joint_id = joint_id;
        st->phase = KRABBY_CAL_EXTEND;
        st->phase_start_ms = now_ms;
        st->extended_feedback = 0;
        st->retracted_feedback = 0;
        reset_stall_watch(st, leg, motor, now_ms);
    }
    krabby_irq_restore(mask);
}

void calibration_tick(leg_t *leg, uint32_t now_ms) {
    cal_state_t *st = state_for(leg);
    if (st == NULL) {
        return;
    }
    bool save = false;
    int save_motor = 0;
    int32_t cal_min = 0;
    int32_t cal_max = 0;
    const uint32_t mask = krabby_irq_save();
    const int motor = motor_index(st->joint_id);
    if (st->phase == KRABBY_CAL_IDLE) {
        /* nothing */
    } else if (motor < 0) {
        st->phase = KRABBY_CAL_IDLE;
    } else if ((now_ms - st->phase_start_ms) >= KRABBY_CAL_STALL_TIMEOUT_MS || read_fault(leg, motor)) {
        cal_finish_idle(leg, st, motor);
    } else {
        switch (st->phase) {
            case KRABBY_CAL_EXTEND:
                safety_set_calibration_drive(leg, motor, KRABBY_CAL_EXTEND_POWER);
                if (hall_stalled(leg, motor, st, now_ms)) {
                    st->extended_feedback = safety_feedback(leg, motor);
                    st->phase = KRABBY_CAL_RETRACT;
                    reset_stall_watch(st, leg, motor, now_ms);
                }
                break;
            case KRABBY_CAL_RETRACT:
                safety_set_calibration_drive(leg, motor, -KRABBY_CAL_RETRACT_POWER);
                if (hall_stalled(leg, motor, st, now_ms)) {
                    st->retracted_feedback = safety_feedback(leg, motor);
                    st->phase = KRABBY_CAL_SAVE;
                }
                break;
            case KRABBY_CAL_SAVE:
                cal_finish_idle(leg, st, motor);
                save = true;
                save_motor = motor;
                cal_min = st->retracted_feedback;
                cal_max = st->extended_feedback;
                break;
            default:
                st->phase = KRABBY_CAL_IDLE;
                break;
        }
    }
    krabby_irq_restore(mask);
    if (save) {
        /* Flash work stays outside the critical section. A refused SAVE keeps the new
         * endpoints in RAM; reporting it is step 4. */
        (void)leg_config_store_calibration(leg, save_motor, cal_min, cal_max);
    }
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
        const int motor = motor_index(st->joint_id);
        st->phase = KRABBY_CAL_IDLE;
        if (motor >= 0) {
            safety_set_calibration_drive(leg, motor, 0);
        }
    }
    krabby_irq_restore(mask);
}
