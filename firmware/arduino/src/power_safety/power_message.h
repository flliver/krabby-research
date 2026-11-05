#pragma once

#include <stdint.h>
#include <string.h>

#define POWER_MSG_PREFIX "PWR"
static constexpr uint8_t POWER_MSG_SCHEMA = 1;

enum class PowerMessageType : uint8_t
{
    PoweringDown,
    ShutdownAck,
    Resuming,
    EmergencyShutdown,
};

inline const char *powerMessageTypeToken(PowerMessageType type)
{
    switch (type)
    {
        case PowerMessageType::PoweringDown: return "POWERING_DOWN";
        case PowerMessageType::ShutdownAck: return "SHUTDOWN_ACK";
        case PowerMessageType::Resuming: return "RESUMING";
        case PowerMessageType::EmergencyShutdown: return "EMERGENCY_SHUTDOWN";
    }
    return "";
}

enum class PoweringDownReason : uint8_t
{
    UnderVoltageSoft,
};

inline const char *powerReasonToken(PoweringDownReason reason)
{
    switch (reason)
    {
        case PoweringDownReason::UnderVoltageSoft: return "under_voltage_soft";
    }
    return "";
}

enum class EmergencyShutdownReason : uint8_t
{
    HardCut,
    OverVoltage,
};

inline const char *powerReasonToken(EmergencyShutdownReason reason)
{
    switch (reason)
    {
        case EmergencyShutdownReason::HardCut: return "hard_cut";
        case EmergencyShutdownReason::OverVoltage: return "over_voltage";
    }
    return "";
}

enum class ResumingReason : uint8_t
{
    VoltageRecovered,
};

inline const char *powerReasonToken(ResumingReason reason)
{
    switch (reason)
    {
        case ResumingReason::VoltageRecovered: return "voltage_recovered";
    }
    return "";
}

inline bool isExactPowerToken(const char *text, const char *expected)
{
    if (text == nullptr || expected == nullptr)
        return false;

    const size_t expectedLength = strlen(expected);
    const size_t actualLength = strlen(text);
    if (actualLength == expectedLength)
        return memcmp(text, expected, expectedLength) == 0;
    return actualLength == expectedLength + 1 &&
           text[expectedLength] == '\r' &&
           memcmp(text, expected, expectedLength) == 0;
}

inline bool isShutdownAckMessage(const char *line, const char *prefix)
{
    if (line == nullptr || prefix == nullptr)
        return false;

    const size_t prefixLength = strlen(prefix);
    if (strncmp(line, prefix, prefixLength) != 0)
        return false;

    const char *cursor = line + prefixLength;
    if (*cursor < '0' || *cursor > '9')
        return false;

    uint16_t schema = 0;
    do
    {
        schema = static_cast<uint16_t>(schema * 10 + (*cursor - '0'));
        if (schema > UINT8_MAX)
            return false;
        ++cursor;
    } while (*cursor >= '0' && *cursor <= '9');

    if (*cursor != ' ' || schema != POWER_MSG_SCHEMA)
        return false;

    return isExactPowerToken(
        cursor + 1, powerMessageTypeToken(PowerMessageType::ShutdownAck));
}

inline bool isShutdownAckLine(const char *line)
{
    return isShutdownAckMessage(line, POWER_MSG_PREFIX " ");
}

// The command dispatcher has already consumed the leading P.
inline bool isShutdownAckPayload(const char *payload)
{
    return isShutdownAckMessage(payload, "WR ");
}
