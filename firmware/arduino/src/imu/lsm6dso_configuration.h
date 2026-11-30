#pragma once

#include <stdint.h>

#include "imu_constants.h"

static constexpr uint8_t LSM6DSO_CTRL1_XL_REGISTER = 0x10;
static constexpr uint8_t LSM6DSO_CTRL2_G_REGISTER = 0x11;
static constexpr uint8_t LSM6DSO_CTRL3_C_REGISTER = 0x12;
static constexpr uint8_t LSM6DSO_CTRL1_XL_CONFIG_MASK = 0xFC;
static constexpr uint8_t LSM6DSO_CTRL1_XL_EXPECTED = 0x6C;
static constexpr uint8_t LSM6DSO_CTRL2_G_CONFIG_MASK = 0xFE;
static constexpr uint8_t LSM6DSO_CTRL2_G_EXPECTED = 0x64;
static constexpr uint8_t LSM6DSO_CTRL3_C_CONFIG_MASK = 0x44;
static constexpr uint8_t LSM6DSO_CTRL3_C_EXPECTED = 0x44;

inline bool lsm6dsoConfigurationMatches(
    uint8_t accelerometerConfiguration,
    uint8_t gyroscopeConfiguration,
    uint8_t commonConfiguration)
{
    return (accelerometerConfiguration & LSM6DSO_CTRL1_XL_CONFIG_MASK) == LSM6DSO_CTRL1_XL_EXPECTED &&
           (gyroscopeConfiguration & LSM6DSO_CTRL2_G_CONFIG_MASK) == LSM6DSO_CTRL2_G_EXPECTED &&
           (commonConfiguration & LSM6DSO_CTRL3_C_CONFIG_MASK) == LSM6DSO_CTRL3_C_EXPECTED;
}

// WHO_AM_I (0x0F) of the accepted chips. The LSM6DSL also reads 0x6A.
static constexpr uint8_t LSM6DSO_WHO_AM_I_REGISTER = 0x0F;
static constexpr uint8_t LSM6DSO_WHO_AM_I_ID = 0x6C;
static constexpr uint8_t LSM6DS3_WHO_AM_I_ID = 0x69;
static constexpr uint8_t LSM6DS3TRC_WHO_AM_I_ID = 0x6A;

inline bool lsm6dsIsSupportedId(uint8_t whoAmI)
{
    return whoAmI == LSM6DSO_WHO_AM_I_ID ||
           whoAmI == LSM6DS3_WHO_AM_I_ID ||
           whoAmI == LSM6DS3TRC_WHO_AM_I_ID;
}

// 0 LSB is LSM6DSO_TEMPERATURE_OFFSET_CELSIUS on all three chips. Only the
// original LSM6DS3 has the coarser 16 LSB/C scale.
inline float lsm6dsTemperatureCelsiusPerLsb(uint8_t whoAmI)
{
    return whoAmI == LSM6DS3_WHO_AM_I_ID
               ? LSM6DS3_TEMPERATURE_CELSIUS_PER_LSB
               : LSM6DSO_TEMPERATURE_CELSIUS_PER_LSB;
}
