#pragma once

#include <stdint.h>

static constexpr int ACTUATOR_PWM_MAXIMUM_MAGNITUDE = 255;

static constexpr unsigned int POT_PROBE_SETTLE_US = 200;
static constexpr unsigned int POT_PROBE_SAMPLE_COUNT = 4;

// Hall encoder joints (quadrature builds). The signed count rises on retract and
// falls on extend, as seen on every hip and knee (FLHL, FLKL, FRKL, RLHL). The
// FRHY yaw counts the other way, but yaws are never driven. The position frame
// is x = SIGN * (count - hallHome), so a higher value means more extended, like
// a pot, and +PWM raises it.
static constexpr int ACTUATOR_HALL_EXTEND_COUNT_SIGN = -1;
// The frame is clamped to +-this before it is narrowed to int16.
static constexpr int ACTUATOR_HALL_POSITION_LIMIT = 30000;

// Encoder T control. PROVISIONAL: set from an on-robot stroke measurement and a
// low-amplitude tuning run with the user present. Edges are hall edges.
//
// Large errors (ACTUATOR_ENC_SMALL_ERROR_EDGES and up) keep hallcal-1125's law:
// PWM = ACTUATOR_ENC_KP x error, capped at ACTUATOR_ENC_MAX_PWM, so a host's
// lead L of 70-130 still drives at PWM L (the laptop's lead servo, PLAN.md).
//
// Small errors (fw3 item 9). On hallcal-1125 PWM = error, and the drive floor
// (the sketch's pwmDeadband, 20) switched any error under about 20 off. Now:
// - a correction starts when the error reaches ACTUATOR_ENC_ERR_DEADBAND_EDGES
//   (any error of ACTUATOR_ENC_STOP_EDGES or more on a target that just moved);
// - it starts at ACTUATOR_ENC_SMALL_START_PWM and ramps (time-paced) toward
//   ACTUATOR_ENC_SMALL_MAX_PWM, just under the ERR STALL band
//   (ACTUATOR_T_STALL_MIN_PWM): a joint that breaks free below it is corrected,
//   and a loaded one that does not (it needs 60-110, runs of 2026-11-30) ends
//   in the 3 s quiet stop with its home kept, never in ERR STALL (PLAN.md C6);
// - the drive is cut at once (no ramp down) when the error falls under
//   ACTUATOR_ENC_STOP_EDGES, and the joint holds until the error reaches
//   ACTUATOR_ENC_ERR_DEADBAND_EDGES again;
// - after ACTUATOR_ENC_MAX_REVERSALS reversals for the same target, a coast
//   past it is not chased: the joint holds there (no limit cycle, whatever the
//   coast), until the target moves by ACTUATOR_ENC_ERR_DEADBAND_EDGES or more.
// The runs' coasts after PWM 0: median 6, p95 10, max 17 edges (RRHL at
// 90-120 edges/s); at the small-error PWM (under 60) 0-4.
static constexpr float ACTUATOR_ENC_KP = 1.0f;
static constexpr int ACTUATOR_ENC_ERR_DEADBAND_EDGES = 8;
static constexpr int ACTUATOR_ENC_STOP_EDGES = 4;
static constexpr int ACTUATOR_ENC_SMALL_ERROR_EDGES = 60;
static constexpr int ACTUATOR_ENC_SMALL_START_PWM = 30;
static constexpr int ACTUATOR_ENC_SMALL_MAX_PWM = 59;
static constexpr uint8_t ACTUATOR_ENC_MAX_REVERSALS = 1;
// A settled joint is at rest after this long with no edge; pushed
// ACTUATOR_ENC_STOP_EDGES or more from where it rested, it may correct
// (and reverse) again (fw3 review F-4: no one-sided dead zone under load).
static constexpr uint16_t ACTUATOR_ENC_REST_MS = 500;
// At most this many such restores per target (until the target moves by the
// hold band or more): a plant that springs back after every stop cannot hunt
// for ever (fw3 review N-3).
static constexpr uint8_t ACTUATOR_ENC_MAX_REST_RESTORES = 3;
// At most this many small-correction starts per target (until the target
// moves by the hold band or more, or a rest restore): a joint that relaxes
// back 5-8 edges toward its load after every stop would otherwise restart
// for ever at 2-3 Hz, each start making progress so no stall window ends it
// (host review round 2, A2). Then it holds, drive off, target kept.
static constexpr uint8_t ACTUATOR_ENC_MAX_CORRECTIONS = 3;
// Once the starts are spent, one more is allowed this long after the last
// (round-2 review F2): a stand hold under an occasional sag is still corrected,
// at most once per refill, and a spring-back makes at most one short drive per
// refill instead of buzzing.
static constexpr uint16_t ACTUATOR_ENC_CORRECTION_REFILL_MS = 2000;
// A Hall joint's drive floor in update(): PWM under this is EN low. The same
// value as the sketch's pwmDeadband, named so the stall guard and the small
// error law use one figure.
static constexpr int ACTUATOR_ENC_DRIVE_FLOOR_PWM = 20;
static constexpr int ACTUATOR_ENC_MAX_PWM = 150;
// The T ramp (fw3 item 8) is paced by time: rampStep PWM per rampInterval ms
// (the sketch's ACTUATOR_CONFIG: 5 per 10 ms, 0 to 150 in 0.3 s) however long
// a loop pass takes. One pass catches up at most this many intervals (60 ms
// at 10 ms), so a pass after a long block cannot jump to full PWM; a new
// target after idle starts its ramp clock afresh.
static constexpr unsigned int ACTUATOR_RAMP_MAX_CATCHUP_STEPS = 6;
// X1, the stand envelope for hip T (fw3): a T that would put a hall hip past
// this many edges from its curl switch is refused (ERR T refused ... (hip
// limit 760)) and that hip's target is stopped. Pose A (hip 591) and the
// first-stand PLAN.md's hips (up to 755) pass. hallcal-1125 let T reach 1059.
// Alternative (looser, compile-time only): 1059, no stand envelope.
#ifndef KRABBY_STAND_HIP_T_MAX_EDGES
#define KRABBY_STAND_HIP_T_MAX_EDGES 760
#endif
static constexpr int ACTUATOR_STAND_HIP_T_MAX_EDGES = KRABBY_STAND_HIP_T_MAX_EDGES;
// The command ports' Stream timeout, set at boot (the sketch's readStringUntil
// waited up to 1 s for a missing newline, the motors running on). A T line
// whose read took this long may be cut short ("0.48" read as "0.4"): it is
// refused whole (ERR T refused ... (line cut short)).
static constexpr uint16_t ACTUATOR_SERIAL_LINE_TIMEOUT_MS = 100;
// T targets stay inside the ends calibration recorded. In the hall frame the
// minStop side is always a retracted end, the actuator's limit switch (hip curl
// end, knee uncurl end; recorded exactly where the count stopped, and an
// overshoot only opens the switch): ACTUATOR_ENC_SWITCH_INSET_EDGES inside it.
// The maxStop side is the knee's compliant leg stop (recorded 0-5 edges
// shallower than a hard push ends; 150 pushes 10-20 edges deeper than 80,
// 2026-11-24): ACTUATOR_ENC_STOP_INSET_EDGES inside it; or a hip's extend
// switch: ACTUATOR_ENC_HIP_EXTEND_INSET_EDGES inside it.
static constexpr int ACTUATOR_ENC_SWITCH_INSET_EDGES = 8;
static constexpr int ACTUATOR_ENC_STOP_INSET_EDGES = 25;
// A hall hip's maxStop is its extend switch, derived as home +
// CAL_HIP_STROKE_EDGES (not switch-verified): T stays this far inside it, so
// the switch remains a hardware backstop (fix round 2026-11-24: "soft limit
// about 10 counts short").
static constexpr int ACTUATOR_ENC_HIP_EXTEND_INSET_EDGES = 10;
// A homed encoder reading this far outside its stroke clears the home.
static constexpr int ACTUATOR_ENC_RANGE_MARGIN_EDGES = 60;

// T stall guard (pot and encoder): a joint driven at this PWM or more that
// moves less than the progress over the window is stopped. Edges or counts.
// Windows are wrapping 16-bit milliseconds.
static constexpr int ACTUATOR_T_STALL_MIN_PWM = 60;
static constexpr int ACTUATOR_T_STALL_MIN_PROGRESS = 3;
static constexpr uint16_t ACTUATOR_T_STALL_WINDOW_MS = 1000;
// Below ACTUATOR_T_STALL_MIN_PWM but above the drive deadband, a joint that
// moves less than the progress over this window is stopped (no ERR line, the
// home is kept: at low PWM no edges are lost).
static constexpr uint16_t ACTUATOR_T_STALL_SLOW_WINDOW_MS = 3000;
// Minimum interval between "ERR T refused" lines, per board.
static constexpr uint16_t ACTUATOR_T_REFUSED_LOG_INTERVAL_MS = 1000;
// SENS line refresh period when no joint state changed.
static constexpr uint16_t ACTUATOR_SENS_PERIOD_MS = 2000;

// LinearActuator::encFlags bits.
// Home proven this boot (a curl end was accepted).
static constexpr uint8_t ACTUATOR_FLAG_HOMED = 0x01;
// Pot limits measured, or the hall stroke known.
static constexpr uint8_t ACTUATOR_FLAG_LIMITS_VALID = 0x02;
// A home was cleared by a guard or a failed move.
static constexpr uint8_t ACTUATOR_FLAG_HOME_LOST = 0x04;
// An ERR line is pending.
static constexpr uint8_t ACTUATOR_FLAG_ERR_STALL = 0x08;
static constexpr uint8_t ACTUATOR_FLAG_ERR_HOME = 0x10;
// A "WARN T quiet stop" line is pending (host review round 3 addition): the
// T stall guard's slow window stopped the joint quietly.
static constexpr uint8_t ACTUATOR_FLAG_WARN_QUIET_STOP = 0x20;

static_assert(ACTUATOR_HALL_EXTEND_COUNT_SIGN * ACTUATOR_HALL_EXTEND_COUNT_SIGN == 1,
              "the hall count sign must be +1 or -1");
static_assert(ACTUATOR_HALL_POSITION_LIMIT > 0 && ACTUATOR_HALL_POSITION_LIMIT < 32767,
              "the hall frame must fit int16");
static_assert(ACTUATOR_ENC_MAX_PWM > 0 && ACTUATOR_ENC_MAX_PWM <= ACTUATOR_PWM_MAXIMUM_MAGNITUDE,
              "encoder PWM cap is outside the actuator PWM range");
static_assert(ACTUATOR_T_STALL_MIN_PWM > 0 && ACTUATOR_T_STALL_MIN_PWM <= ACTUATOR_ENC_MAX_PWM,
              "the stall guard must be reachable by the encoder PWM cap");
static_assert(ACTUATOR_T_STALL_SLOW_WINDOW_MS > ACTUATOR_T_STALL_WINDOW_MS,
              "the low-PWM stall window must be longer than the stall window");
static_assert(ACTUATOR_ENC_SMALL_MAX_PWM < ACTUATOR_T_STALL_MIN_PWM,
              "a small correction must stay below the ERR STALL band (PLAN.md C6)");
static_assert(ACTUATOR_ENC_SMALL_ERROR_EDGES * ACTUATOR_ENC_KP >= ACTUATOR_T_STALL_MIN_PWM,
              "the large-error law must take over where it reaches the ERR STALL band");
static_assert(ACTUATOR_ENC_SMALL_START_PWM >= ACTUATOR_ENC_DRIVE_FLOOR_PWM &&
                  ACTUATOR_ENC_SMALL_START_PWM <= ACTUATOR_ENC_SMALL_MAX_PWM,
              "a small correction starts above the drive floor");
static_assert(ACTUATOR_ENC_STOP_EDGES > 0 && ACTUATOR_ENC_STOP_EDGES < ACTUATOR_ENC_ERR_DEADBAND_EDGES,
              "the stop band must sit inside the hold band");
static_assert(ACTUATOR_STAND_HIP_T_MAX_EDGES >= 755,
              "X1 must pass pose A (hip 591) and the first-stand PLAN.md (hips to 755); never 560");
