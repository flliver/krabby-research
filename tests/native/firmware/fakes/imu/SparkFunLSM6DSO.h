#pragma once

// Register-level stand-in for the pinned SparkFun LSM6DSO driver (git 4addc5ff).
// begin() and the setters follow the library's read-modify-write sequences, so
// the log shows the register traffic the real driver would produce.
#include <Arduino.h>
#include <Wire.h>
#include <stdint.h>

#include <map>
#include <set>
#include <string>
#include <vector>

#define DEFAULT_ADDRESS 0x6B
#define ALT_ADDRESS 0x6A

typedef enum
{
    IMU_SUCCESS = 0x00,
    IMU_HW_ERROR,
    IMU_NOT_SUPPORTED,
    IMU_OUT_OF_BOUNDS,
    IMU_ALL_ONES_WARNING,
    IMU_GENERIC_ERROR = 0xFF,
} status_t;

namespace lsm6dso_native {

struct Chip
{
    uint8_t whoAmI = 0x6C;
    uint8_t registers[256] = {};
};

struct State
{
    // A chip here answers begin() at its address.
    std::map<uint8_t, Chip> chips;
    // Setter and register traffic: "begin 6B", "setAccelRange 8", "R10", "W10=0C".
    std::vector<std::string> log;
    std::set<uint8_t> failedReads;   // readRegister returns IMU_HW_ERROR
    std::set<uint8_t> failedWrites;  // writeRegister returns IMU_HW_ERROR
    std::set<std::string> failedSetters;  // by name, e.g. "setGyroRange": returns false
};

inline State &state()
{
    static State instance;
    return instance;
}

inline void reset() { state() = State{}; }

// Log entries in order, joined with ' '.
inline std::string joinedLog()
{
    std::string joined;
    for (const std::string &entry : state().log)
        joined += (joined.empty() ? "" : " ") + entry;
    return joined;
}

inline std::string hexByte(uint8_t value)
{
    const char digits[] = "0123456789ABCDEF";
    return std::string(1, digits[value >> 4]) + digits[value & 0x0F];
}

// Logs the setter call; true when it should fail without touching a register.
inline bool callFails(const std::string &name)
{
    state().log.push_back(name);
    return state().failedSetters.count(name.substr(0, name.find(' '))) != 0;
}

}  // namespace lsm6dso_native

class LSM6DSO
{
public:
    bool begin(uint8_t address = DEFAULT_ADDRESS, TwoWire &i2cPort = Wire);
    status_t readRegister(uint8_t *outputPointer, uint8_t address);
    bool setIncrement(bool enable = true);
    bool setAccelRange(uint8_t range);
    bool setAccelDataRate(uint16_t rate);
    bool setGyroRange(uint16_t range);
    bool setGyroDataRate(uint16_t rate);
    bool setBlockDataUpdate(bool enable);

private:
    status_t writeRegister(uint8_t address, uint8_t value);
    // The library's setters: read, mask, OR in the field, write back.
    bool updateRegister(uint8_t address, uint8_t keepMask, uint8_t bits);

    uint8_t address_ = 0;
};

inline bool LSM6DSO::begin(uint8_t address, TwoWire &)
{
    if (address != DEFAULT_ADDRESS && address != ALT_ADDRESS)
        return false;
    lsm6dso_native::state().log.push_back("begin " + lsm6dso_native::hexByte(address));
    address_ = address;
    return lsm6dso_native::state().chips.count(address) != 0;
}

inline status_t LSM6DSO::readRegister(uint8_t *outputPointer, uint8_t address)
{
    lsm6dso_native::State &state = lsm6dso_native::state();
    state.log.push_back("R" + lsm6dso_native::hexByte(address));
    const auto chip = state.chips.find(address_);
    if (chip == state.chips.end() || state.failedReads.count(address) != 0)
        return IMU_HW_ERROR;
    *outputPointer = address == 0x0F ? chip->second.whoAmI : chip->second.registers[address];
    return IMU_SUCCESS;
}

inline status_t LSM6DSO::writeRegister(uint8_t address, uint8_t value)
{
    lsm6dso_native::State &state = lsm6dso_native::state();
    state.log.push_back("W" + lsm6dso_native::hexByte(address) + "=" + lsm6dso_native::hexByte(value));
    const auto chip = state.chips.find(address_);
    if (chip == state.chips.end() || state.failedWrites.count(address) != 0)
        return IMU_HW_ERROR;
    chip->second.registers[address] = value;
    return IMU_SUCCESS;
}

inline bool LSM6DSO::updateRegister(uint8_t address, uint8_t keepMask, uint8_t bits)
{
    uint8_t value = 0;
    if (readRegister(&value, address) != IMU_SUCCESS)
        return false;
    value = static_cast<uint8_t>((value & keepMask) | bits);
    return writeRegister(address, value) == IMU_SUCCESS;
}

// The library ignores the enable argument of setIncrement and setBlockDataUpdate.
inline bool LSM6DSO::setIncrement(bool enable)
{
    if (lsm6dso_native::callFails(enable ? "setIncrement 1" : "setIncrement 0"))
        return false;
    return updateRegister(0x12, 0xFD, 0x04);
}

inline bool LSM6DSO::setAccelRange(uint8_t range)
{
    if (lsm6dso_native::callFails("setAccelRange " + std::to_string(range)))
        return false;
    uint8_t value = 0;
    if (readRegister(&value, 0x10) != IMU_SUCCESS)
        return false;
    // getAccelFullScale() reads CTRL8_XL; only a 16 g request depends on it.
    uint8_t fullScaleRegister = 0;
    readRegister(&fullScaleRegister, 0x17);
    const uint8_t bits = range == 2 ? 0x00 : range == 4 ? 0x08 : range == 8 ? 0x0C : 0x04;
    return writeRegister(0x10, static_cast<uint8_t>((value & 0xF3) | bits)) == IMU_SUCCESS;
}

inline bool LSM6DSO::setAccelDataRate(uint16_t rate)
{
    if (lsm6dso_native::callFails("setAccelDataRate " + std::to_string(rate)))
        return false;
    uint8_t value = 0;
    if (readRegister(&value, 0x10) != IMU_SUCCESS)
        return false;
    // getAccelHighPerf() reads CTRL6_C.
    uint8_t highPerformanceRegister = 0;
    readRegister(&highPerformanceRegister, 0x15);
    const uint8_t bits = rate == 416 ? 0x60 : 0x00;
    return writeRegister(0x10, static_cast<uint8_t>((value & 0x0F) | bits)) == IMU_SUCCESS;
}

inline bool LSM6DSO::setGyroRange(uint16_t range)
{
    if (lsm6dso_native::callFails("setGyroRange " + std::to_string(range)))
        return false;
    return updateRegister(0x11, 0xF0, range == 500 ? 0x04 : 0x00);
}

inline bool LSM6DSO::setGyroDataRate(uint16_t rate)
{
    if (lsm6dso_native::callFails("setGyroDataRate " + std::to_string(rate)))
        return false;
    return updateRegister(0x11, 0x0F, rate == 416 ? 0x60 : 0x00);
}

inline bool LSM6DSO::setBlockDataUpdate(bool enable)
{
    if (lsm6dso_native::callFails(enable ? "setBlockDataUpdate 1" : "setBlockDataUpdate 0"))
        return false;
    return updateRegister(0x12, 0xBF, 0x40);
}
