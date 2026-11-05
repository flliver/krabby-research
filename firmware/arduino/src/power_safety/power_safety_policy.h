#pragma once

#include <stdint.h>

#include "power_safety_constants.h"

// Keep in sync with firmware.interfaces.battery_telemetry.
enum class PackVoltageRegion : uint8_t
{
    Normal = 0,
    Warn = 1,
    SoftCut = 2,
    HardCut = 3,
    OverVolt = 4,
    AboveRecovery = 5,
};

enum class PowerSafetyState : uint8_t
{
    Operating = 0,
    PoweringDown = 1,
    Sleep = 2,
    Resuming = 3,
    OverVoltageLockout = 4,
};

enum class PowerSafetyAction : uint8_t
{
    None = 0,
    BeginSoftCutShutdown,
    BeginHardCutShutdown,
    OverVoltageShutdown,
    BeginResume,
    CompleteShutdown,
    CompleteResume,
};

struct PowerSafetyEvaluation
{
    PowerSafetyAction action;
    uint16_t belowSoftTicks;
    uint16_t belowHardTicks;
};

inline PackVoltageRegion classifyPackVoltage(Volts packVoltage)
{
    if (packVoltage.value() > PACK_OVER_VOLT_THRESHOLD.value())
        return PackVoltageRegion::OverVolt;
    if (packVoltage.value() > PACK_RECOVERY_THRESHOLD.value())
        return PackVoltageRegion::AboveRecovery;
    if (packVoltage.value() > PACK_WARNING_THRESHOLD.value())
        return PackVoltageRegion::Normal;
    if (packVoltage.value() > PACK_SOFT_CUT_THRESHOLD.value())
        return PackVoltageRegion::Warn;
    if (packVoltage.value() > PACK_HARD_CUT_THRESHOLD.value())
        return PackVoltageRegion::SoftCut;
    return PackVoltageRegion::HardCut;
}

inline uint16_t incrementDebounceTicks(uint16_t ticks, uint8_t limit)
{
    return ticks < limit ? static_cast<uint16_t>(ticks + 1) : limit;
}

// Rules are listed in priority order; the first match wins.
inline PowerSafetyEvaluation choosePowerSafetyAction(
    PowerSafetyState state,
    PackVoltageRegion region,
    bool isReadingValid,
    uint16_t belowSoftTicks,
    uint16_t belowHardTicks,
    bool isShutdownCompletionDue)
{
    if (!isReadingValid || state == PowerSafetyState::OverVoltageLockout)
        return {
            isShutdownCompletionDue
                ? PowerSafetyAction::CompleteShutdown
                : PowerSafetyAction::None,
            0, 0};

    // A hard-cut sample is also below soft cut, so it counts toward both.
    const bool isBelowSoftCut = region == PackVoltageRegion::SoftCut ||
        region == PackVoltageRegion::HardCut;
    const uint16_t nextBelowSoftTicks = isBelowSoftCut
        ? incrementDebounceTicks(belowSoftTicks, SOFT_CUT_DEBOUNCE_TICKS)
        : 0;
    const uint16_t nextBelowHardTicks = region == PackVoltageRegion::HardCut
        ? incrementDebounceTicks(belowHardTicks, HARD_CUT_DEBOUNCE_TICKS)
        : 0;
    const auto evaluation = [&](PowerSafetyAction action) {
        return PowerSafetyEvaluation{action, nextBelowSoftTicks, nextBelowHardTicks};
    };

    if (region == PackVoltageRegion::OverVolt)
        return evaluation(PowerSafetyAction::OverVoltageShutdown);

    if (state == PowerSafetyState::Sleep &&
        region == PackVoltageRegion::AboveRecovery)
        return evaluation(PowerSafetyAction::BeginResume);

    if (isShutdownCompletionDue)
        return evaluation(PowerSafetyAction::CompleteShutdown);

    if (nextBelowHardTicks >= HARD_CUT_DEBOUNCE_TICKS &&
        state != PowerSafetyState::Sleep)
        return evaluation(PowerSafetyAction::BeginHardCutShutdown);

    if (nextBelowSoftTicks >= SOFT_CUT_DEBOUNCE_TICKS &&
        (state == PowerSafetyState::Operating ||
         state == PowerSafetyState::Resuming))
        return evaluation(PowerSafetyAction::BeginSoftCutShutdown);

    if (state == PowerSafetyState::Resuming)
        return evaluation(PowerSafetyAction::CompleteResume);

    return evaluation(PowerSafetyAction::None);
}

inline uint32_t orinForceOffDelay(bool isShutdownAcknowledged)
{
    return isShutdownAcknowledged ? ORIN_ACKED_OFF_MS : ORIN_FORCE_OFF_MS;
}

inline bool isShutdownCompletionDue(
    uint32_t now,
    uint32_t armedAt,
    bool isArmed,
    bool isPowerCommandedOn,
    bool isShutdownAcknowledged)
{
    if (!isArmed || !isPowerCommandedOn)
        return false;
    const uint32_t elapsed = static_cast<uint32_t>(now - armedAt);
    return elapsed >= orinForceOffDelay(isShutdownAcknowledged);
}
