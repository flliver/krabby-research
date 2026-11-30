#pragma once

#include <stddef.h>
#include <stdint.h>

#include "../actuator/calibration_constants.h"
#include "../actuator/calibration_text_sink.h"
#include "power_calibration_command.h"

// Actuator calibration command, after the leading 'C' has been consumed:
//   C [ACTUATOR] [LEGS] [SEEK|SWEEP] [pwm]
// Bare C runs SEEK then SWEEP at CAL_DEFAULT_PWM on every leg; SEEK or SWEEP
// selects one pass; pwm is a decimal integer in [CAL_PWM_MIN, CAL_PWM_MAX].
// LEGS (fw3 item 1) is a comma list without spaces of FL, FR, RL, ML, RR and
// MR (for example FL,RR); without it every leg runs. Tokens are
// case-insensitive. A command whose first token is PWR_SENSE belongs to the
// power-monitor calibration and is left to parsePowerCalibrationCommand().
// fw3 item 2, the host watchdog (actuator/host_watchdog.h):
//   C KA    the keep-alive: feeds the watchdog, answers nothing, and never
//           stops a calibration run (the leader relays it to its followers);
//   C WDOG  each board answers "WDOG <ROLE> on timeout_ms=..." (the leader
//           relays it to its followers, whose answers it forwards).

static const char ACTUATOR_CALIBRATION_SEEK_TOKEN[] = "SEEK";
static const char ACTUATOR_CALIBRATION_SWEEP_TOKEN[] = "SWEEP";

enum class ActuatorCalibrationCommandKind : uint8_t
{
    PowerSensor,     // C PWR_SENSE ...: not an actuator command
    Run,             // valid; request holds the passes, PWM and legs
    Invalid,         // malformed; nothing may move
    KeepAlive,       // C KA: the host watchdog's keep-alive
    WatchdogStatus,  // C WDOG: each board's watchdog line
};

// Robot leg bits (fw3 item 1), in board order: FRONT's FL (leg A) and FR
// (leg B), LEFT's RL and ML, RIGHT's RR and MR.
static constexpr uint8_t CAL_LEG_FL = 0x01;
static constexpr uint8_t CAL_LEG_FR = 0x02;
static constexpr uint8_t CAL_LEG_RL = 0x04;
static constexpr uint8_t CAL_LEG_ML = 0x08;
static constexpr uint8_t CAL_LEG_RR = 0x10;
static constexpr uint8_t CAL_LEG_MR = 0x20;
static constexpr uint8_t CAL_LEGS_ALL = 0x3F;

struct ActuatorCalibrationRequest
{
    uint8_t passes;  // CAL_PASS_SEEK, CAL_PASS_SWEEP or CAL_PASS_ALL
    int pwm;
    // CAL_LEG_* bits; 0 = every leg. The sketch builds its request as
    // {CAL_PASS_ALL, CAL_DEFAULT_PWM}, so on the AVR this field starts at 0
    // unless the parser sets it.
    uint8_t legMask;
};

// The two legs of board `board` (0 FRONT, 1 LEFT, 2 RIGHT) in a robot leg
// mask, as that board's own mask (bit 0 its leg A, bit 1 its leg B).
inline uint8_t calibrationBoardLegs(uint8_t robotLegs, uint8_t board)
{
    return static_cast<uint8_t>((robotLegs >> (2U * board)) & 0x03U);
}

// Case-insensitive token compare against a KRABBY_FLASH_LITERAL.
inline bool calibrationTokenEqualsFlash(const char *token, const char *flashExpected)
{
    if (token == nullptr)
        return false;
    for (;; ++token, ++flashExpected)
    {
        const char expected = KRABBY_FLASH_CHAR(flashExpected);
        if (powerCalibrationAsciiUpper(*token) != expected)
            return false;
        if (expected == '\0')
            return true;
    }
}

// The CAL_LEG_* bit of a two-letter leg name (case-insensitive), else 0.
inline uint8_t calibrationLegBit(char first, char second)
{
    const char a = powerCalibrationAsciiUpper(first);
    const char b = powerCalibrationAsciiUpper(second);
    if (b != 'L' && b != 'R')
        return 0;
    const uint8_t right = b == 'R' ? 1U : 0U;
    if (a == 'F')
        return static_cast<uint8_t>(CAL_LEG_FL << right);
    if (a == 'R' && b == 'L')
        return CAL_LEG_RL;
    if (a == 'M' && b == 'L')
        return CAL_LEG_ML;
    if (a == 'R' && b == 'R')
        return CAL_LEG_RR;
    if (a == 'M' && b == 'R')
        return CAL_LEG_MR;
    return 0;
}

// A LEGS token: two-letter leg names separated by single commas. 0 when the
// token is not one.
inline uint8_t parseCalibrationLegs(const char *token)
{
    if (token == nullptr || *token == '\0')
        return 0;
    uint8_t mask = 0;
    for (;;)
    {
        if (token[0] == '\0' || token[1] == '\0')
            return 0;
        const uint8_t bit = calibrationLegBit(token[0], token[1]);
        if (bit == 0)
            return 0;
        mask = static_cast<uint8_t>(mask | bit);
        token += 2;
        if (*token == '\0')
            return mask;
        if (*token != ',')
            return 0;
        ++token;
    }
}

// Decimal digits only, within [CAL_PWM_MIN, CAL_PWM_MAX].
inline bool parseActuatorCalibrationPwm(const char *token, int &pwm)
{
    if (token == nullptr || *token == '\0')
        return false;

    int value = 0;
    for (; *token != '\0'; ++token)
    {
        if (*token < '0' || *token > '9' || value > CAL_PWM_MAX)
            return false;
        value = value * 10 + (*token - '0');
    }
    if (value < CAL_PWM_MIN || value > CAL_PWM_MAX)
        return false;

    pwm = value;
    return true;
}

// request is written only for Run.
inline ActuatorCalibrationCommandKind parseActuatorCalibrationCommand(
    size_t tokenCount,
    const char *const *tokens,
    ActuatorCalibrationRequest &request)
{
    if (tokenCount == 0)
    {
        request.passes = CAL_PASS_ALL;
        request.pwm = CAL_DEFAULT_PWM;
        return ActuatorCalibrationCommandKind::Run;
    }
    if (tokens == nullptr)
        return ActuatorCalibrationCommandKind::Invalid;
    if (powerCalibrationTokenEquals(tokens[0], POWER_SENSOR_CALIBRATION_TARGET))
        return ActuatorCalibrationCommandKind::PowerSensor;
    if (tokenCount == 1 && calibrationTokenEqualsFlash(tokens[0], KRABBY_FLASH_LITERAL("KA")))
        return ActuatorCalibrationCommandKind::KeepAlive;
    if (tokenCount == 1 && calibrationTokenEqualsFlash(tokens[0], KRABBY_FLASH_LITERAL("WDOG")))
        return ActuatorCalibrationCommandKind::WatchdogStatus;

    size_t index = 0;
    if (powerCalibrationTokenEquals(tokens[index], ACTUATOR_CALIBRATION_TARGET))
        ++index;

    uint8_t legMask = 0;
    if (index < tokenCount)
    {
        legMask = parseCalibrationLegs(tokens[index]);
        if (legMask != 0)
            ++index;
    }

    uint8_t passes = CAL_PASS_ALL;
    if (index < tokenCount &&
        powerCalibrationTokenEquals(tokens[index], ACTUATOR_CALIBRATION_SEEK_TOKEN))
    {
        passes = CAL_PASS_SEEK;
        ++index;
    }
    else if (index < tokenCount &&
             powerCalibrationTokenEquals(tokens[index], ACTUATOR_CALIBRATION_SWEEP_TOKEN))
    {
        passes = CAL_PASS_SWEEP;
        ++index;
    }

    int pwm = CAL_DEFAULT_PWM;
    if (index < tokenCount)
    {
        if (!parseActuatorCalibrationPwm(tokens[index], pwm))
            return ActuatorCalibrationCommandKind::Invalid;
        ++index;
    }
    if (index != tokenCount)
        return ActuatorCalibrationCommandKind::Invalid;

    request.passes = passes;
    request.pwm = pwm;
    request.legMask = legMask;
    return ActuatorCalibrationCommandKind::Run;
}

// Prints "usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm <min>-<max>, LEGS like FL,RR"
// without a line end.
inline void printActuatorCalibrationUsage(CalibrationTextSink &out)
{
    out.printFlash(KRABBY_FLASH_LITERAL("usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm "));
    out.printNumber(CAL_PWM_MIN);
    out.printChar('-');
    out.printNumber(CAL_PWM_MAX);
    out.printFlash(KRABBY_FLASH_LITERAL(", LEGS like FL,RR"));
}

// Prints the legs of a robot leg mask, "FL,FR,RL,ML,RR,MR" order (all when 0).
inline void printCalibrationLegs(CalibrationTextSink &out, uint8_t robotLegs)
{
    if ((robotLegs & CAL_LEGS_ALL) == 0)
        robotLegs = CAL_LEGS_ALL;
    bool first = true;
    for (uint8_t bit = 0; bit < 6; ++bit)
    {
        if ((robotLegs & (1U << bit)) == 0)
            continue;
        if (!first)
            out.printChar(',');
        first = false;
        const char *names = KRABBY_FLASH_LITERAL("FLFRRLMLRRMR");
        out.printChar(KRABBY_FLASH_CHAR(names + 2 * bit));
        out.printChar(KRABBY_FLASH_CHAR(names + 2 * bit + 1));
    }
}
