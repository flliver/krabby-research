#include <deque>
#include <map>
#include <string>
#include <vector>

#include "unity.h"

#include "src/imu/lsm6dso_adapter.h"

// ---- Arduino environment -------------------------------------------------

Print Serial;
static uint32_t fakeNow;
static std::vector<unsigned long> delays;
static std::deque<int> sdaReads;
static int sdaDefault;
static std::vector<std::string> pinEvents;

unsigned long millis() { return fakeNow; }
void delay(unsigned long milliseconds) { delays.push_back(milliseconds); }
void delayMicroseconds(unsigned int) {}
void pinMode(uint8_t, uint8_t) {}
void digitalWrite(uint8_t pin, uint8_t) { pinEvents.push_back(pin == SCL ? "scl" : "sda"); }
int digitalRead(uint8_t)
{
    if (sdaReads.empty())
        return sdaDefault;
    const int value = sdaReads.front();
    sdaReads.pop_front();
    return value;
}

// ---- I2C devices behind the TwoWire fake ----------------------------------

// ACK status 0, address NACK 2, timeout 5.
struct BusDevice : wire_native::Device
{
    uint8_t status = 2;
    std::vector<uint8_t> sample;

    uint8_t transmit(const std::vector<uint8_t> &) override { return status; }
    std::vector<uint8_t> receive(uint8_t count) override
    {
        std::vector<uint8_t> bytes = sample;
        if (bytes.size() > count)
            bytes.resize(count);
        return bytes;
    }
};

static std::map<uint8_t, BusDevice> bus;
static const uint8_t PROBED_ADDRESSES[] = {0x6A, 0x6B, 0x3D, 0x40, 0x41};

void setUp()
{
    Wire.reset();
    lsm6dso_native::reset();
    Serial.output.clear();
    fakeNow = 0;
    delays.clear();
    sdaReads.clear();
    sdaDefault = HIGH;
    pinEvents.clear();
    bus.clear();
    for (uint8_t address : PROBED_ADDRESSES)
        Wire.state().devices[address] = &bus[address];
}

void tearDown() {}

// ---- helpers ----------------------------------------------------------------

static void pushInt16(std::vector<uint8_t> &bytes, int16_t value)
{
    bytes.push_back(static_cast<uint8_t>(value & 0xFF));
    bytes.push_back(static_cast<uint8_t>((static_cast<uint16_t>(value) >> 8) & 0xFF));
}

// OUT_TEMP, gyro XYZ, accel XYZ: the 14-byte burst from register 0x20.
static std::vector<uint8_t> burst(
    int16_t temperature, int16_t gx, int16_t gy, int16_t gz, int16_t ax, int16_t ay, int16_t az)
{
    std::vector<uint8_t> bytes;
    for (int16_t value : {temperature, gx, gy, gz, ax, ay, az})
        pushInt16(bytes, value);
    return bytes;
}

static std::vector<uint8_t> restingBurst() { return burst(0, 0, 0, 0, 0, 0, 4096); }

// A chip that answers I2C at address and reads back its identity.
static void placeChip(uint8_t address, uint8_t whoAmI)
{
    bus[address].status = 0;
    bus[address].sample = restingBurst();
    lsm6dso_native::Chip &chip = lsm6dso_native::state().chips[address];
    chip = lsm6dso_native::Chip{};
    chip.whoAmI = whoAmI;
    chip.registers[0x12] = 0x04;  // CTRL3_C reset value
}

static std::vector<uint8_t> transmittedAddresses()
{
    std::vector<uint8_t> addresses;
    for (const wire_native::Event &event : Wire.state().events)
        if (event.name == "wire.transmit")
            addresses.push_back(static_cast<uint8_t>(event.args[0]));
    return addresses;
}

static size_t countEvents(const char *name)
{
    size_t count = 0;
    for (const wire_native::Event &event : Wire.state().events)
        if (event.name == name)
            ++count;
    return count;
}

static void assertLog(const std::string &expected)
{
    TEST_ASSERT_EQUAL_STRING(expected.c_str(), lsm6dso_native::joinedLog().c_str());
}

static void assertSerial(const std::string &expected)
{
    TEST_ASSERT_EQUAL_STRING(expected.c_str(), Serial.output.c_str());
}

static void assertResult(Lsm6dsoInitializationResult expected, Lsm6dsoInitializationResult actual)
{
    TEST_ASSERT_EQUAL(static_cast<int>(expected), static_cast<int>(actual));
}

static void assertCalibration(ImuCalibrationResult expected, ImuCalibrationResult actual)
{
    TEST_ASSERT_EQUAL(static_cast<int>(expected), static_cast<int>(actual));
}

static const char *const SCAN_ALL_ABSENT = "I2C scan: 0x6A - 0x6B - 0x3D - 0x40 - 0x41 -\n";
static const char *const SCAN_IMU_ONLY_6B = "I2C scan: 0x6A - 0x6B ok 0x3D - 0x40 - 0x41 -\n";
static const char *const SCAN_IMU_ONLY_6A = "I2C scan: 0x6A ok 0x6B - 0x3D - 0x40 - 0x41 -\n";

// What initialize() asked the driver to do before fw3, in order, after begin().
static const char *const CONFIGURATION_LOG =
    "setIncrement 1 R12 W12=04 "
    "setAccelRange 8 R10 R17 W10=0C "
    "setAccelDataRate 416 R10 R15 W10=6C "
    "setGyroRange 500 R11 W11=04 "
    "setGyroDataRate 416 R11 W11=64 "
    "setBlockDataUpdate 1 R12 W12=44";

static Lsm6dsoInitializationResult initializeChipAt(Lsm6dsoAdapter &adapter, uint8_t address, uint8_t whoAmI)
{
    placeChip(address, whoAmI);
    return adapter.initialize();
}

// ---- I2C boot scan --------------------------------------------------------------

static void scan_reports_every_absent_device()
{
    printI2cBootScan(Serial);

    assertSerial(SCAN_ALL_ABSENT);
}

static void scan_reports_the_devices_that_answer()
{
    bus[0x6B].status = 0;
    bus[0x40].status = 0;
    bus[0x41].status = 0;

    printI2cBootScan(Serial);

    assertSerial("I2C scan: 0x6A - 0x6B ok 0x3D - 0x40 ok 0x41 ok\n");
}

static void scan_probes_only_the_five_known_addresses_in_order_and_clears_the_flag_first()
{
    printI2cBootScan(Serial);

    const std::vector<uint8_t> expected(PROBED_ADDRESSES, PROBED_ADDRESSES + 5);
    TEST_ASSERT_TRUE(expected == transmittedAddresses());

    // clear, begin, end, query: once per probe, in that order.
    std::vector<std::string> names;
    for (const wire_native::Event &event : Wire.state().events)
        names.push_back(event.name);
    const std::vector<std::string> probe = {
        "wire.clearTimeout", "wire.transmit", "wire.endTransmission", "wire.getTimeout"};
    TEST_ASSERT_EQUAL_UINT(probe.size() * 5, names.size());
    for (size_t index = 0; index < names.size(); ++index)
        TEST_ASSERT_EQUAL_STRING(probe[index % probe.size()].c_str(), names[index].c_str());
    TEST_ASSERT_EQUAL_UINT(0, Wire.state().errors.size());
}

static void scan_stops_at_a_timeout_and_marks_the_rest_skipped()
{
    bus[0x6B].status = 0;
    bus[0x3D].status = 5;

    printI2cBootScan(Serial);

    assertSerial("I2C scan: 0x6A - 0x6B ok 0x3D timeout 0x40 skipped 0x41 skipped\n");
    // A hung bus costs one probe's timeout: nothing after the 0x3D probe is sent.
    const std::vector<uint8_t> expected = {0x6A, 0x6B, 0x3D};
    TEST_ASSERT_TRUE(expected == transmittedAddresses());
}

static void scan_timeout_on_the_first_and_last_probe()
{
    bus[0x6A].status = 5;
    printI2cBootScan(Serial);
    assertSerial("I2C scan: 0x6A timeout 0x6B skipped 0x3D skipped 0x40 skipped 0x41 skipped\n");
    TEST_ASSERT_EQUAL_UINT(1, transmittedAddresses().size());

    setUp();
    bus[0x41].status = 5;
    printI2cBootScan(Serial);
    assertSerial("I2C scan: 0x6A - 0x6B - 0x3D - 0x40 - 0x41 timeout\n");
}

static void scan_clears_a_stale_timeout_flag_before_each_probe()
{
    Wire.state().timeout = true;
    bus[0x6A].status = 0;

    printI2cBootScan(Serial);

    assertSerial(SCAN_IMU_ONLY_6A);
}

static void hex_bytes_are_padded_to_two_digits()
{
    printHexByte(Serial, 0x00);
    printHexByte(Serial, 0x05);
    printHexByte(Serial, 0x6A);
    printHexByte(Serial, 0xFF);

    assertSerial("0x000x050x6A0xFF");
}

// ---- chip detection and configuration ---------------------------------------------

static void lsm6dso_at_the_primary_address_is_configured_exactly_as_before()
{
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::Ok, initializeChipAt(adapter, 0x6B, 0x6C));

    assertSerial(std::string(SCAN_IMU_ONLY_6B) + "IMU: LSM6DSO id 0x6C at 0x6B\n");
    // Before fw3 the traffic was "begin 6B" and then the configuration; the
    // only addition is the WHO_AM_I read behind begin().
    assertLog(std::string("begin 6B R0F ") + CONFIGURATION_LOG);
    const lsm6dso_native::Chip &chip = lsm6dso_native::state().chips[0x6B];
    TEST_ASSERT_EQUAL_HEX8(0x6C, chip.registers[0x10]);
    TEST_ASSERT_EQUAL_HEX8(0x64, chip.registers[0x11]);
    TEST_ASSERT_EQUAL_HEX8(0x44, chip.registers[0x12]);
    TEST_ASSERT_TRUE(lsm6dsoConfigurationMatches(chip.registers[0x10], chip.registers[0x11], chip.registers[0x12]));
    TEST_ASSERT_EQUAL_UINT(1, delays.size());
    TEST_ASSERT_EQUAL_UINT(LSM6DSO_TURN_ON_TIME_MS, delays[0]);
    TEST_ASSERT_EQUAL_UINT(1, countEvents("wire.begin"));
}

static void lsm6dso_at_the_alternate_address_is_found_after_the_primary()
{
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::Ok, initializeChipAt(adapter, 0x6A, 0x6C));

    assertSerial(std::string(SCAN_IMU_ONLY_6A) + "IMU: LSM6DSO id 0x6C at 0x6A\n");
    assertLog(std::string("begin 6B begin 6A R0F ") + CONFIGURATION_LOG);
}

static void lsm6ds3_is_accepted_with_the_same_register_writes()
{
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::Ok, initializeChipAt(adapter, 0x6A, 0x69));

    assertSerial(std::string(SCAN_IMU_ONLY_6A) + "IMU: LSM6DS3 id 0x69 at 0x6A\n");
    assertLog(std::string("begin 6B begin 6A R0F ") + CONFIGURATION_LOG);
    const lsm6dso_native::Chip &chip = lsm6dso_native::state().chips[0x6A];
    TEST_ASSERT_EQUAL_HEX8(0x6C, chip.registers[0x10]);
    TEST_ASSERT_EQUAL_HEX8(0x64, chip.registers[0x11]);
    TEST_ASSERT_EQUAL_HEX8(0x44, chip.registers[0x12]);
}

static void lsm6ds3tr_c_is_accepted_at_either_address()
{
    Lsm6dsoAdapter first;
    assertResult(Lsm6dsoInitializationResult::Ok, initializeChipAt(first, 0x6B, 0x6A));
    assertSerial(std::string(SCAN_IMU_ONLY_6B) + "IMU: LSM6DS3TR-C id 0x6A at 0x6B\n");
    assertLog(std::string("begin 6B R0F ") + CONFIGURATION_LOG);

    setUp();
    Lsm6dsoAdapter second;
    assertResult(Lsm6dsoInitializationResult::Ok, initializeChipAt(second, 0x6A, 0x6A));
    assertSerial(std::string(SCAN_IMU_ONLY_6A) + "IMU: LSM6DS3TR-C id 0x6A at 0x6A\n");
}

static void unknown_id_is_not_used_and_the_other_address_is_tried()
{
    placeChip(0x6B, 0x12);
    placeChip(0x6A, 0x6C);
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::Ok, adapter.initialize());

    assertSerial(
        "I2C scan: 0x6A ok 0x6B ok 0x3D - 0x40 - 0x41 -\n"
        "IMU: unknown id 0x12 at 0x6B, not used\n"
        "IMU: LSM6DSO id 0x6C at 0x6A\n");
    // The unknown device is never configured.
    assertLog(std::string("begin 6B R0F begin 6A R0F ") + CONFIGURATION_LOG);
    const lsm6dso_native::Chip &unknown = lsm6dso_native::state().chips[0x6B];
    TEST_ASSERT_EQUAL_HEX8(0x00, unknown.registers[0x10]);
    TEST_ASSERT_EQUAL_HEX8(0x04, unknown.registers[0x12]);
}

static void unknown_ids_at_both_addresses_are_not_detected()
{
    placeChip(0x6B, 0x05);
    placeChip(0x6A, 0xFF);
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::NotDetected, adapter.initialize());

    assertSerial(
        "I2C scan: 0x6A ok 0x6B ok 0x3D - 0x40 - 0x41 -\n"
        "IMU: unknown id 0x05 at 0x6B, not used\n"
        "IMU: unknown id 0xFF at 0x6A, not used\n");
    assertLog("begin 6B R0F begin 6A R0F");
    TEST_ASSERT_EQUAL_UINT(0, delays.size());
}

static void ids_next_to_the_accepted_ones_are_rejected()
{
    // Neighbours of the accepted IDs, plus an all-zero read.
    const uint8_t rejected[] = {0x68, 0x6B, 0x6D, 0x00};
    for (uint8_t whoAmI : rejected)
    {
        setUp();
        placeChip(0x6B, whoAmI);
        Lsm6dsoAdapter adapter;
        assertResult(Lsm6dsoInitializationResult::NotDetected, adapter.initialize());
        TEST_ASSERT_FALSE(lsm6dsIsSupportedId(whoAmI));
    }
    TEST_ASSERT_TRUE(lsm6dsIsSupportedId(0x6C));
    TEST_ASSERT_TRUE(lsm6dsIsSupportedId(0x69));
    TEST_ASSERT_TRUE(lsm6dsIsSupportedId(0x6A));
}

static void no_device_at_either_address_is_not_detected_and_prints_no_chip_line()
{
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::NotDetected, adapter.initialize());

    assertSerial(SCAN_ALL_ABSENT);
    assertLog("begin 6B begin 6A");
    assertCalibration(ImuCalibrationResult::ReadFailed, [&adapter]() {
        struct NoStorage
        {
            void load(ImuCalibrationRecord &record) { record = ImuCalibrationRecord{}; }
            void writeRecord(const ImuCalibrationRecord &) {}
            void updateMagic(uint8_t) {}
        } storage;
        return adapter.calibrate(storage, [](unsigned long) {});
    }());
}

static void a_failed_who_am_i_read_after_begin_skips_that_address()
{
    placeChip(0x6B, 0x6C);
    lsm6dso_native::state().failedReads.insert(0x0F);
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::NotDetected, adapter.initialize());

    assertSerial(std::string(SCAN_IMU_ONLY_6B));
    assertLog("begin 6B R0F begin 6A");
}

static void configuration_failure_keeps_the_chip_line_and_leaves_the_sensor_unused()
{
    const uint8_t failingRegisters[] = {0x10, 0x11, 0x12};
    for (uint8_t reg : failingRegisters)
    {
        for (int failWrite = 0; failWrite <= 1; ++failWrite)
        {
            setUp();
            placeChip(0x6B, 0x69);
            (failWrite ? lsm6dso_native::state().failedWrites : lsm6dso_native::state().failedReads)
                .insert(reg);
            Lsm6dsoAdapter adapter;

            assertResult(Lsm6dsoInitializationResult::ConfigurationFailed, adapter.initialize());

            assertSerial(std::string(SCAN_IMU_ONLY_6B) + "IMU: LSM6DS3 id 0x69 at 0x6B\n");
            TEST_ASSERT_EQUAL_UINT(0, delays.size());
            // No sensor is selected, so a measurement cannot reach the bus.
            const size_t transmitsBefore = countEvents("wire.transmit");
            TEST_ASSERT_FALSE(adapter.measure().didSucceed());
            TEST_ASSERT_EQUAL_UINT(transmitsBefore, countEvents("wire.transmit"));
        }
    }
}

static void the_configuration_stops_at_the_first_failing_setter()
{
    placeChip(0x6B, 0x6C);
    lsm6dso_native::state().failedWrites.insert(0x11);
    Lsm6dsoAdapter adapter;

    assertResult(Lsm6dsoInitializationResult::ConfigurationFailed, adapter.initialize());

    assertLog(
        "begin 6B R0F setIncrement 1 R12 W12=04 "
        "setAccelRange 8 R10 R17 W10=0C "
        "setAccelDataRate 416 R10 R15 W10=6C "
        "setGyroRange 500 R11 W11=04");
}

static void each_setter_failing_stops_the_configuration_there()
{
    const char *const setters[] = {
        "setIncrement", "setAccelRange", "setAccelDataRate",
        "setGyroRange", "setGyroDataRate", "setBlockDataUpdate"};
    size_t calls = 0;
    for (const char *setter : setters)
    {
        ++calls;
        setUp();
        placeChip(0x6B, 0x6C);
        lsm6dso_native::state().failedSetters.insert(setter);
        Lsm6dsoAdapter adapter;

        assertResult(Lsm6dsoInitializationResult::ConfigurationFailed, adapter.initialize());

        size_t setterCalls = 0;
        for (const std::string &entry : lsm6dso_native::state().log)
            setterCalls += entry.compare(0, 3, "set") == 0;
        TEST_ASSERT_EQUAL_UINT(calls, setterCalls);
        TEST_ASSERT_EQUAL_UINT(0, delays.size());
    }
}

// ---- temperature scale --------------------------------------------------------------

static float temperatureForRaw(uint8_t whoAmI, int16_t rawTemperature)
{
    Lsm6dsoAdapter adapter;
    TEST_ASSERT_EQUAL(
        static_cast<int>(Lsm6dsoInitializationResult::Ok),
        static_cast<int>(initializeChipAt(adapter, 0x6B, whoAmI)));
    bus[0x6B].sample = burst(rawTemperature, 0, 0, 0, 0, 0, 4096);
    const ImuMeasurement measurement = adapter.measure();
    TEST_ASSERT_TRUE(measurement.didSucceed());
    return measurement.temperature.value();
}

static void temperature_scale_follows_the_detected_chip()
{
    TEST_ASSERT_EQUAL_FLOAT(26.0f, temperatureForRaw(0x6C, 256));
    setUp();
    TEST_ASSERT_EQUAL_FLOAT(26.0f, temperatureForRaw(0x6A, 256));
    setUp();
    TEST_ASSERT_EQUAL_FLOAT(26.0f, temperatureForRaw(0x69, 16));

    setUp();
    TEST_ASSERT_EQUAL_FLOAT(41.0f, temperatureForRaw(0x69, 256));
    setUp();
    TEST_ASSERT_EQUAL_FLOAT(23.0f, temperatureForRaw(0x6A, -512));
    setUp();
    TEST_ASSERT_EQUAL_FLOAT(25.0f, temperatureForRaw(0x69, 0));
    setUp();
    TEST_ASSERT_EQUAL_FLOAT(9.0f, temperatureForRaw(0x69, -256));
}

static void temperature_scale_table_covers_each_accepted_id()
{
    TEST_ASSERT_EQUAL_FLOAT(1.0f / 256.0f, lsm6dsTemperatureCelsiusPerLsb(0x6C));
    TEST_ASSERT_EQUAL_FLOAT(1.0f / 256.0f, lsm6dsTemperatureCelsiusPerLsb(0x6A));
    TEST_ASSERT_EQUAL_FLOAT(1.0f / 16.0f, lsm6dsTemperatureCelsiusPerLsb(0x69));
    TEST_ASSERT_EQUAL_FLOAT(LSM6DSO_TEMPERATURE_CELSIUS_PER_LSB, lsm6dsTemperatureCelsiusPerLsb(0x6C));
}

// ---- measurement path (LSM6DSO unchanged) ----------------------------------------------

static void lsm6dso_measurement_matches_the_datasheet_scales()
{
    Lsm6dsoAdapter adapter;
    TEST_ASSERT_EQUAL(
        static_cast<int>(Lsm6dsoInitializationResult::Ok),
        static_cast<int>(initializeChipAt(adapter, 0x6B, 0x6C)));
    Wire.state().events.clear();
    bus[0x6B].sample = burst(512, 1000, -2000, 3000, 4096, -8192, 100);

    const ImuMeasurement measurement = adapter.measure();

    TEST_ASSERT_TRUE(measurement.didSucceed());
    // The telemetry formulas, spelled out: 1/256 C, 17.5 mdps and 0.244 mg per LSB.
    TEST_ASSERT_EQUAL_FLOAT(512 * (1.0f / 256.0f) + 25.0f, measurement.temperature.value());
    TEST_ASSERT_EQUAL_FLOAT(
        1000 * (0.0175f * RADIANS_PER_DEGREE), measurement.angularRate[0].value());
    TEST_ASSERT_EQUAL_FLOAT(
        -2000 * (0.0175f * RADIANS_PER_DEGREE), measurement.angularRate[1].value());
    TEST_ASSERT_EQUAL_FLOAT(
        3000 * (0.0175f * RADIANS_PER_DEGREE), measurement.angularRate[2].value());
    TEST_ASSERT_EQUAL_FLOAT(
        4096 * (0.000244f * METERS_PER_SECOND_SQUARED_PER_G), measurement.acceleration[0].value());
    TEST_ASSERT_EQUAL_FLOAT(
        -8192 * (0.000244f * METERS_PER_SECOND_SQUARED_PER_G), measurement.acceleration[1].value());
    TEST_ASSERT_EQUAL_FLOAT(
        100 * (0.000244f * METERS_PER_SECOND_SQUARED_PER_G), measurement.acceleration[2].value());
    TEST_ASSERT_FLOAT_WITHIN(0.0005f, 27.0f, measurement.temperature.value());
    TEST_ASSERT_FLOAT_WITHIN(0.0005f, 0.30543f, measurement.angularRate[0].value());
    TEST_ASSERT_FLOAT_WITHIN(0.005f, 9.8008f, measurement.acceleration[0].value());

    // One register-pointer write, a repeated start, a 14-byte read.
    TEST_ASSERT_EQUAL_UINT(1, countEvents("wire.transmit"));
    TEST_ASSERT_EQUAL_UINT(1, countEvents("wire.request"));
    const std::vector<wire_native::Event> &events = Wire.state().events;
    TEST_ASSERT_EQUAL_STRING("wire.transmit", events[0].name.c_str());
    TEST_ASSERT_EQUAL_INT(0x6B, events[0].args[0]);
    TEST_ASSERT_EQUAL_STRING("wire.write", events[1].name.c_str());
    TEST_ASSERT_EQUAL_INT(0x20, events[1].args[0]);
    TEST_ASSERT_EQUAL_STRING("wire.endTransmission", events[2].name.c_str());
    TEST_ASSERT_EQUAL_INT(0, events[2].args[0]);
    TEST_ASSERT_EQUAL_STRING("wire.request", events[3].name.c_str());
    TEST_ASSERT_EQUAL_INT(0x6B, events[3].args[0]);
    TEST_ASSERT_EQUAL_INT(14, events[3].args[1]);
    TEST_ASSERT_EQUAL_INT(1, events[3].args[2]);
}

static void motion_on_any_axis_is_accepted_without_a_configuration_check()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    // A reset sensor, but real motion data: the check is not consulted.
    lsm6dso_native::state().chips[0x6B].registers[0x10] = 0;
    lsm6dso_native::state().log.clear();

    for (int axis = 0; axis < 6; ++axis)
    {
        int16_t value[6] = {0, 0, 0, 0, 0, 0};
        value[axis] = 1;
        bus[0x6B].sample = burst(0, value[0], value[1], value[2], value[3], value[4], value[5]);
        TEST_ASSERT_TRUE(adapter.measure().didSucceed());
    }
    assertLog("");
}

static void an_all_zero_sample_needs_the_expected_configuration()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    bus[0x6B].sample = burst(0, 0, 0, 0, 0, 0, 0);

    TEST_ASSERT_TRUE(adapter.measure().didSucceed());
    assertLog(std::string("begin 6B R0F ") + CONFIGURATION_LOG + " R10 R11 R12");
}

static void an_all_zero_sample_from_a_reset_sensor_is_rejected_for_each_register()
{
    const uint8_t registers[] = {0x10, 0x11, 0x12};
    for (uint8_t reg : registers)
    {
        // Reset value in one register at a time, then an unreadable register.
        for (int unreadable = 0; unreadable <= 1; ++unreadable)
        {
            setUp();
            Lsm6dsoAdapter adapter;
            initializeChipAt(adapter, 0x6B, 0x6C);
            bus[0x6B].sample = burst(0, 0, 0, 0, 0, 0, 0);
            if (unreadable)
                lsm6dso_native::state().failedReads.insert(reg);
            else
                lsm6dso_native::state().chips[0x6B].registers[reg] = 0;

            TEST_ASSERT_FALSE(adapter.measure().didSucceed());
        }
    }
}

static void transport_failures_invalidate_the_measurement()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);

    bus[0x6B].status = 2;  // register-pointer write NACKed
    TEST_ASSERT_FALSE(adapter.measure().didSucceed());

    setUp();
    Lsm6dsoAdapter shortRead;
    initializeChipAt(shortRead, 0x6B, 0x6C);
    bus[0x6B].sample.resize(13);  // requestFrom reports 13, not 14
    TEST_ASSERT_FALSE(shortRead.measure().didSucceed());
}

static void scripted_bus_faults_invalidate_the_measurement()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    // Take 0x6B off the device map so scripted transfers answer it.
    Wire.state().devices.erase(0x6B);

    // The register pointer write is refused.
    wire_native::Transfer noWrite;
    noWrite.address = 0x6B;
    noWrite.written = 0;
    Wire.state().transfers.push_back(noWrite);
    TEST_ASSERT_FALSE(adapter.measure().didSucceed());

    // The count is reported but the bytes run out before the 14th.
    setUp();
    Lsm6dsoAdapter second;
    initializeChipAt(second, 0x6B, 0x6C);
    Wire.state().devices.erase(0x6B);
    wire_native::Transfer truncated;
    truncated.address = 0x6B;
    truncated.reported = 14;
    truncated.bytes = std::vector<uint8_t>(13, 0x01);
    Wire.state().transfers.push_back(truncated);
    TEST_ASSERT_FALSE(second.measure().didSucceed());
}

static void measuring_before_initialization_reads_nothing()
{
    Lsm6dsoAdapter adapter;

    TEST_ASSERT_FALSE(adapter.measure().didSucceed());

    TEST_ASSERT_EQUAL_UINT(0, countEvents("wire.transmit"));
    assertSerial("");
}

// ---- recovery ---------------------------------------------------------------------------

// A failed read now, then the bus comes back: three ticks later recovery runs.
static void failThenRestore(Lsm6dsoAdapter &adapter, uint8_t address)
{
    bus[address].status = 2;
    TEST_ASSERT_FALSE(adapter.measure().didSucceed());
    bus[address].status = 0;
}

static void recovery_reconfigures_without_rescanning_or_repeating_the_chip_line()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    const std::string bootOutput = Serial.output;
    lsm6dso_native::state().log.clear();
    Wire.state().events.clear();
    // The sensor lost power: back to its reset registers.
    placeChip(0x6B, 0x6C);

    failThenRestore(adapter, 0x6B);
    TEST_ASSERT_FALSE(adapter.measure().didSucceed());  // second bad tick
    TEST_ASSERT_TRUE(lsm6dso_native::state().log.empty());
    TEST_ASSERT_TRUE(adapter.measure().didSucceed());   // third tick: recovery

    assertSerial(bootOutput);
    assertLog(std::string("begin 6B R0F ") + CONFIGURATION_LOG);
    TEST_ASSERT_EQUAL_UINT(1, countEvents("wire.end"));
    // Only the IMU is ever addressed: no scan of 0x6A, 0x3D, 0x40, 0x41.
    for (uint8_t address : transmittedAddresses())
        TEST_ASSERT_EQUAL_HEX8(0x6B, address);
}

static void recovery_does_not_print_for_a_swapped_or_missing_or_unconfigurable_sensor()
{
    // A different chip appears at the same address: used silently, new scale.
    Lsm6dsoAdapter swapped;
    initializeChipAt(swapped, 0x6B, 0x6C);
    const std::string bootOutput = Serial.output;
    failThenRestore(swapped, 0x6B);
    lsm6dso_native::state().chips[0x6B].whoAmI = 0x69;
    bus[0x6B].sample = burst(16, 0, 0, 0, 0, 0, 4096);
    swapped.measure();
    const ImuMeasurement afterSwap = swapped.measure();
    TEST_ASSERT_TRUE(afterSwap.didSucceed());
    TEST_ASSERT_EQUAL_FLOAT(26.0f, afterSwap.temperature.value());
    assertSerial(bootOutput);

    // An unknown ID shows up: recovery fails quietly and keeps failing.
    setUp();
    Lsm6dsoAdapter wrongId;
    initializeChipAt(wrongId, 0x6B, 0x6C);
    const std::string wrongIdBoot = Serial.output;
    failThenRestore(wrongId, 0x6B);
    lsm6dso_native::state().chips[0x6B].whoAmI = 0x12;
    wrongId.measure();
    TEST_ASSERT_FALSE(wrongId.measure().didSucceed());
    assertSerial(wrongIdBoot);

    // The sensor disappears: recovery cannot find it.
    setUp();
    Lsm6dsoAdapter missing;
    initializeChipAt(missing, 0x6B, 0x6C);
    const std::string missingBoot = Serial.output;
    failThenRestore(missing, 0x6B);
    lsm6dso_native::state().chips.clear();
    missing.measure();
    TEST_ASSERT_FALSE(missing.measure().didSucceed());
    assertSerial(missingBoot);

    // The configuration is refused.
    setUp();
    Lsm6dsoAdapter refused;
    initializeChipAt(refused, 0x6B, 0x6C);
    const std::string refusedBoot = Serial.output;
    failThenRestore(refused, 0x6B);
    lsm6dso_native::state().failedWrites.insert(0x10);
    refused.measure();
    TEST_ASSERT_FALSE(refused.measure().didSucceed());
    assertSerial(refusedBoot);
}

static void recovery_attempts_are_rate_limited()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    lsm6dso_native::state().chips.clear();  // recovery will find nothing
    failThenRestore(adapter, 0x6B);
    fakeNow = 5000;
    adapter.measure();
    adapter.measure();  // third bad tick: first attempt
    const size_t attempts = countEvents("wire.end");
    TEST_ASSERT_EQUAL_UINT(1, attempts);

    for (int tick = 0; tick < 5; ++tick)
        adapter.measure();
    TEST_ASSERT_EQUAL_UINT(1, countEvents("wire.end"));  // too soon

    fakeNow += IMU_RECOVERY_RETRY_INTERVAL_MS;
    adapter.measure();
    TEST_ASSERT_EQUAL_UINT(2, countEvents("wire.end"));
}

static void recovery_clocks_a_held_bus_free_before_reconfiguring()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    failThenRestore(adapter, 0x6B);
    adapter.measure();
    // Latch check sees SDA low, the clear sees it low, then one pulse releases it.
    sdaReads = {LOW, LOW, HIGH, HIGH};
    pinEvents.clear();

    TEST_ASSERT_TRUE(adapter.measure().didSucceed());

    // Exactly one clock pulse was needed.
    size_t sclEdges = 0;
    for (const std::string &event : pinEvents)
        sclEdges += event == "scl";
    TEST_ASSERT_EQUAL_UINT(1, sclEdges);
}

static void a_stuck_bus_latches_recovery_until_sda_is_released()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6B, 0x6C);
    failThenRestore(adapter, 0x6B);
    adapter.measure();
    sdaDefault = LOW;
    lsm6dso_native::state().log.clear();

    TEST_ASSERT_FALSE(adapter.measure().didSucceed());  // nine clocks fail: Stuck
    TEST_ASSERT_TRUE(lsm6dso_native::state().log.empty());

    // While SDA stays low, the next attempt does not even clock.
    fakeNow += IMU_RECOVERY_RETRY_INTERVAL_MS;
    pinEvents.clear();
    adapter.measure();
    adapter.measure();
    TEST_ASSERT_FALSE(adapter.measure().didSucceed());
    TEST_ASSERT_TRUE(pinEvents.empty());

    // SDA released: the latch opens and the sensor is reconfigured.
    sdaDefault = HIGH;
    fakeNow += IMU_RECOVERY_RETRY_INTERVAL_MS;
    adapter.measure();
    adapter.measure();
    TEST_ASSERT_TRUE(adapter.measure().didSucceed());
}

// ---- calibration through the adapter -------------------------------------------------------

struct RecordingStorage
{
    ImuCalibrationRecord record{};
    void load(ImuCalibrationRecord &out) { out = record; }
    void writeRecord(const ImuCalibrationRecord &written) { record = written; }
    void updateMagic(uint8_t magic) { record.magic = magic; }
};

static void calibration_captures_from_the_detected_sensor()
{
    Lsm6dsoAdapter adapter;
    initializeChipAt(adapter, 0x6A, 0x69);
    RecordingStorage storage;

    assertCalibration(
        ImuCalibrationResult::Captured, adapter.calibrate(storage, [](unsigned long) {}));
    TEST_ASSERT_EQUAL_HEX8(EEPROM_IMU_CAL_MAGIC, storage.record.magic);

    // A stored record is reused without touching the sensor again.
    const size_t transmits = countEvents("wire.transmit");
    assertCalibration(
        ImuCalibrationResult::Loaded, adapter.calibrate(storage, [](unsigned long) {}));
    TEST_ASSERT_EQUAL_UINT(transmits, countEvents("wire.transmit"));
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(scan_reports_every_absent_device);
    RUN_TEST(scan_reports_the_devices_that_answer);
    RUN_TEST(scan_probes_only_the_five_known_addresses_in_order_and_clears_the_flag_first);
    RUN_TEST(scan_stops_at_a_timeout_and_marks_the_rest_skipped);
    RUN_TEST(scan_timeout_on_the_first_and_last_probe);
    RUN_TEST(scan_clears_a_stale_timeout_flag_before_each_probe);
    RUN_TEST(hex_bytes_are_padded_to_two_digits);
    RUN_TEST(lsm6dso_at_the_primary_address_is_configured_exactly_as_before);
    RUN_TEST(lsm6dso_at_the_alternate_address_is_found_after_the_primary);
    RUN_TEST(lsm6ds3_is_accepted_with_the_same_register_writes);
    RUN_TEST(lsm6ds3tr_c_is_accepted_at_either_address);
    RUN_TEST(unknown_id_is_not_used_and_the_other_address_is_tried);
    RUN_TEST(unknown_ids_at_both_addresses_are_not_detected);
    RUN_TEST(ids_next_to_the_accepted_ones_are_rejected);
    RUN_TEST(no_device_at_either_address_is_not_detected_and_prints_no_chip_line);
    RUN_TEST(a_failed_who_am_i_read_after_begin_skips_that_address);
    RUN_TEST(configuration_failure_keeps_the_chip_line_and_leaves_the_sensor_unused);
    RUN_TEST(the_configuration_stops_at_the_first_failing_setter);
    RUN_TEST(each_setter_failing_stops_the_configuration_there);
    RUN_TEST(temperature_scale_follows_the_detected_chip);
    RUN_TEST(temperature_scale_table_covers_each_accepted_id);
    RUN_TEST(lsm6dso_measurement_matches_the_datasheet_scales);
    RUN_TEST(motion_on_any_axis_is_accepted_without_a_configuration_check);
    RUN_TEST(an_all_zero_sample_needs_the_expected_configuration);
    RUN_TEST(an_all_zero_sample_from_a_reset_sensor_is_rejected_for_each_register);
    RUN_TEST(transport_failures_invalidate_the_measurement);
    RUN_TEST(scripted_bus_faults_invalidate_the_measurement);
    RUN_TEST(measuring_before_initialization_reads_nothing);
    RUN_TEST(recovery_reconfigures_without_rescanning_or_repeating_the_chip_line);
    RUN_TEST(recovery_does_not_print_for_a_swapped_or_missing_or_unconfigurable_sensor);
    RUN_TEST(recovery_attempts_are_rate_limited);
    RUN_TEST(recovery_clocks_a_held_bus_free_before_reconfiguring);
    RUN_TEST(a_stuck_bus_latches_recovery_until_sda_is_released);
    RUN_TEST(calibration_captures_from_the_detected_sensor);
    return UNITY_END();
}
