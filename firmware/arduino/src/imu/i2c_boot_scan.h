#pragma once

#include <Arduino.h>
#include <Wire.h>
#include <stdint.h>

#include "imu_constants.h"

// Boot-time diagnostic: which of the front board's I2C devices answer.
static constexpr uint8_t I2C_BOOT_SCAN_ADDRESS_COUNT = 5;
static constexpr uint8_t I2C_BOOT_SCAN_OLED_ADDRESS = 0x3D;
static constexpr uint8_t I2C_BOOT_SCAN_PACK_MONITOR_ADDRESS = 0x40;
static constexpr uint8_t I2C_BOOT_SCAN_MIDPOINT_MONITOR_ADDRESS = 0x41;

// Two hex digits behind "0x"; Print's HEX drops the leading zero.
inline void printHexByte(Print &out, uint8_t value)
{
    out.print(F("0x"));
    if (value < 0x10)
        out.print(F("0"));
    out.print(value, HEX);
}

// Computed rather than tabled: an AVR array would sit in RAM.
inline uint8_t i2cBootScanAddress(uint8_t index)
{
    return index == 0   ? LSM6DSO_ALTERNATE_ADDRESS
           : index == 1 ? LSM6DSO_PRIMARY_ADDRESS
           : index == 2 ? I2C_BOOT_SCAN_OLED_ADDRESS
           : index == 3 ? I2C_BOOT_SCAN_PACK_MONITOR_ADDRESS
                        : I2C_BOOT_SCAN_MIDPOINT_MONITOR_ADDRESS;
}

// One line: "I2C scan: 0x6A ok 0x6B - 0x3D - 0x40 - 0x41 -". A probe that trips
// the Wire timeout is reported and ends the scan, so a hung bus costs one
// timeout; the remaining addresses read "skipped".
inline void printI2cBootScan(Print &out)
{
    out.print(F("I2C scan:"));
    bool isBusHung = false;
    for (uint8_t index = 0; index < I2C_BOOT_SCAN_ADDRESS_COUNT; ++index)
    {
        const uint8_t address = i2cBootScanAddress(index);
        out.print(F(" "));
        printHexByte(out, address);
        out.print(F(" "));

        if (isBusHung)
        {
            out.print(F("skipped"));
            continue;
        }

        Wire.clearWireTimeoutFlag();
        Wire.beginTransmission(address);
        const bool didAcknowledge = Wire.endTransmission() == 0;
        if (Wire.getWireTimeoutFlag())
        {
            isBusHung = true;
            out.print(F("timeout"));
        }
        else
        {
            out.print(didAcknowledge ? F("ok") : F("-"));
        }
    }
    out.println();
}
