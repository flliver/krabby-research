/*
 * Krabby-Uno: 18-Joint Distributed Controller (3 boards × 6 actuators)
 * Front: FL + FR, on USB. Left: RL + ML, on pins 14/15 (Serial3). Right: MR + RR, on pins 16/17 (Serial2).
 * All three boards use the same pinout; role election selects which 6 actuators this board drives.
 */

#include <Arduino.h>
// Use overloads, including unit-preserving abs, instead of Arduino's macro.
#undef abs
#include <EEPROM.h>
#include <math.h>
#include "src/imu/imu_calibrator.h"
#include "src/imu/lsm6dso_adapter.h"
#include "src/display/ssd1306_adapter.h"
#include "src/display/display_renderer.h"
#include "src/display/display_frame_model.h"
#include "board_pins.h"
#include "eeprom_layout.h"
#include "eeprom_storage.h"
#include "command.h"
#include "actuator_manager.h"
#include "src/actuator/actuator_role_names.h"
#include "src/imu/imu_constants.h"
#include "src/telemetry.h"
#include "src/power_monitor/ina228_provider.h"
#include "src/power_monitor/power_calibration.h"
#include "src/power_monitor/power_measurement.h"
#include "src/cli/power_calibration_command.h"
#include "src/power_monitor/power_monitor_constants.h"
#include "src/power_monitor/voltage_validity.h"
#include "src/power_safety/power_safety_controller.h"
#include "src/power_safety/power_safety_latch.h"
#include "src/power_safety/power_message.h"
#include "src/periodic_timer.h"
#include "version.h"
#include "src/controller/board_role_election.hpp"

// --- Serial: left follower = Serial1 (TX1/RX1 on Krabby-Uno v0.1 shield), right follower = Serial2 ---
#define SERIAL_LEFT  Serial1  // pins 18 (TX1), 19 (RX1) — Krabby-Uno v0.1 shield Serial1 connector
#define SERIAL_RIGHT Serial2   // pins 16 (TX2), 17 (RX2) — Krabby-Uno v0.1 shield Serial2 connector
// Exact on the Mega's 16 MHz clock, with headroom for the leader to transmit
// joint data from all three controller boards plus I2C sensor data.
#define BAUD_RATE 250000
#define SYNC_TOKEN "SYNC"
#define ASSIGN_LEFT  "ROLE:LEFT"
#define ASSIGN_RIGHT "ROLE:RIGHT"

BoardRole currentRole = ROLE_UNKNOWN;

ControllerFreshnessTracker controllerFreshnessTrackers[BOARD_ROLE_COUNT];
ActuatorStatus latestActuatorStatus[ActuatorId::ActuatorCount];
ImuMeasurement imuMeasurement;
Ssd1306Adapter oledDisplay;
DisplayRenderer<Ssd1306Adapter> oledRenderer(oledDisplay);
unsigned long lastOledDrawMilliseconds = 0;
constexpr unsigned long OLED_REDRAW_INTERVAL_MILLISECONDS = 250;

static void saveRole(BoardRole r) { saveBoardRoleHintToEeprom(r); }

static BoardRole loadRole() { return loadBoardRoleHintFromEeprom(); }

static bool i2cAddressResponds(uint8_t address)
{
    Wire.clearWireTimeoutFlag();
    Wire.beginTransmission(address);
    return Wire.endTransmission() == 0;
}

static bool hasFrontImu()
{
    Wire.begin();
    Wire.setClock(I2C_DEFAULT_BUS_CLOCK_HZ);
    Wire.setWireTimeout(I2C_BUS_TIMEOUT_MICROSECONDS, true);
    return i2cAddressResponds(LSM6DSO_PRIMARY_ADDRESS) ||
           i2cAddressResponds(LSM6DSO_ALTERNATE_ADDRESS);
}

// Six physical slots are identical on every board; role election only selects names.
static const size_t ACT_COUNT = ACTUATOR_ROLE_NAME_COUNT;

static const LinearActuator::SlotConfig ACTUATOR_SLOTS[ACT_COUNT] = {
    {PIN_S0_PWMR, PIN_S0_PWML, PIN_S0_EN, A6, A0, 0},
    {PIN_S1_PWMR, PIN_S1_PWML, PIN_S1_EN, A7, A1, 1},
    {PIN_S2_PWMR, PIN_S2_PWML, PIN_S2_EN, A8, A2, 2},
    {PIN_S3_PWMR, PIN_S3_PWML, PIN_S3_EN, A9, A3, 3},
    {PIN_S4_PWMR, PIN_S4_PWML, PIN_S4_EN, A10, A4, 4},
    {PIN_S5_PWMR, PIN_S5_PWML, PIN_S5_EN, A11, A5, 5},
};

const LinearActuator::ControlConfig ACTUATOR_CONFIG = {
    5,  // PWM_RAMP_STEP
    10, // RAMP_INTERVAL_MS
    20, // PWM_DEADBAND
    10, // PWM_ERROR_DEADBAND
    2.0 // Kp
};

// Built once after role election (this board drives exactly six joints).
LinearActuator *boardActuators[ACT_COUNT] = {};
ActuatorManager *actuatorManager = nullptr;
HardwareSerial *mainSerial = nullptr;  // USB (front) or uplink (left/right)
HardwareSerial *leftSerial = nullptr;  // serial to left board (from front only)
HardwareSerial *rightSerial = nullptr; // serial to right board (from front only)

static void instantiateActuatorsForRole(BoardRole role)
{
    const char *const *names = actuatorNamesForRole(role);
    for (size_t i = 0; i < ACT_COUNT; i++)
        boardActuators[i] = new LinearActuator(names[i], ACTUATOR_SLOTS[i], ACTUATOR_CONFIG);
    actuatorManager = new ActuatorManager(boardActuators, ACT_COUNT);
}

const size_t CMD_BUF_SIZE = 18;
Command cmdBuf[CMD_BUF_SIZE];

unsigned long lastTelemetry = 0;
// Schedules blocking OLED writes after telemetry.
bool wasTelemetryEmittedOnPreviousLoop = false;

// Leader-only INA228s share the IMU/OLED bus. Pack measures V/I/P/charge
// using the external shunt; midpoint supplies battery A voltage.
// Adapter availability is tracked independently at each address.
PowerSafetyController powerSafetyController;
PeriodicTimer powerStatusLedToggleTimer(
    POWER_STATUS_LED_TOGGLE_INTERVAL_MS);
PeriodicTimer powerSafetyDisplayRefreshTimer(
    POWER_SAFETY_DISPLAY_REFRESH_INTERVAL_MS);
static void writeOrinPowerEnabledToPin(bool isPowerEnabled);
static void recheckPackAfterLatchedBoot();

Ina228Provider packPowerProvider(PACK_POWER_MONITOR_ADDRESS,
    PACK_SHUNT_RESISTANCE_OHMS, PACK_SHUNT_MAX_CURRENT_AMPS, true);
Ina228Provider midpointPowerProvider(MIDPOINT_POWER_MONITOR_ADDRESS);

// Current power readings shared by telemetry and the deferred OLED render.
Volts inferredBattBVoltage(NAN);
PowerMonitorMeasurement packMeasurement;
PowerMonitorMeasurement midpointMeasurement;
// --- I2C sensor cluster (Milestone 16) — leader board only ---
// The LSM6DSO IMU rides the leader's telemetry tick; followers never touch the bus.
Lsm6dsoAdapter imuSensor;
static_assert(
    sizeof(ImuCalibrationRecord) == EEPROM_IMU_CAL_SIZE,
    "update EEPROM_IMU_CAL_SIZE in eeprom_layout.h");

static void logPowerSafetyTransitionResult(
    PowerSafetyTransitionResult result)
{
    if (result == PowerSafetyTransitionResult::PersistenceFailed)
        Serial.println(F("POWER SAFETY: EEPROM verification failed."));
}

PowerCalibration powerCalibration;

static void logImuInitFailure(Lsm6dsoInitializationResult result)
{
    if (result == Lsm6dsoInitializationResult::NotDetected)
    {
        Serial.println(F("IMU CAL: LSM6DSO not detected at configured addresses; shipping valid=0."));
        return;
    }

    if (result == Lsm6dsoInitializationResult::ConfigurationFailed)
    {
        Serial.println(F("IMU CAL: LSM6DSO detected but register configuration failed; shipping valid=0."));
        return;
    }

    Serial.println(F("IMU CAL: unexpected initialization result; shipping valid=0."));
}

static void logImuCalibrationResult(ImuCalibrationResult result)
{
    switch (result)
    {
        case ImuCalibrationResult::Loaded:
            Serial.println(F("IMU CAL: loaded from EEPROM."));
            break;
        case ImuCalibrationResult::Captured:
            Serial.println(F("IMU CAL: gyro bias captured and saved to EEPROM."));
            break;
        case ImuCalibrationResult::ReadFailed:
            Serial.println(F("IMU CAL: sensor read failed; bias left at zero, not saved."));
            break;
        case ImuCalibrationResult::MotionDetected:
            Serial.println(F("IMU CAL: motion detected; bias left at zero, not saved."));
            break;
        case ImuCalibrationResult::VerificationFailed:
            Serial.println(F("IMU CAL: EEPROM verification failed; bias left at zero."));
            break;
    }
}

static void printPowerMonitorDiagnostics(
    const __FlashStringHelper *label,
    Ina228Adapter &monitor)
{
    const auto ina228Diagnostics = monitor.readDiagnostics();
    Serial.print(F("INA228 DIAG: "));
    Serial.print(label);
    if (!ina228Diagnostics.isValid)
    {
        Serial.println(F(" register read failed"));
        return;
    }

    Serial.print(F(" adc=0x"));
    Serial.print(ina228Diagnostics.adcConfig, HEX);
    Serial.print(F(" mode=0x"));
    Serial.print(ina228Diagnostics.adcMode, HEX);
    Serial.print(F(" vbus=0x"));
    Serial.print(ina228Diagnostics.busVoltageRegister, HEX);
    Serial.print(F(" register_voltage_V="));
    Serial.print(ina228Diagnostics.decodedBusVoltage.value(), 4);
    Serial.print(F(" sparkfun_driver_voltage_V="));
    Serial.println(monitor.readBusVoltage().value(), 4);
}

static void printPowerCalibration()
{
    // F() keeps these literals in flash; this bench-only text would otherwise
    // cost most of a kilobyte of the Mega's 8 KB of SRAM.
    Serial.print(F("POWER CAL: packVoltageOffset=")); Serial.print(powerCalibration.packVoltageOffset().value(), 4);
    Serial.print(F(" midpointVoltageOffset="));      Serial.print(powerCalibration.midpointVoltageOffset().value(), 4);
    Serial.print(F(" packShuntCal="));               Serial.println(powerCalibration.packShuntScale(), 5);
    printPowerMonitorDiagnostics(F("Pack"), packPowerProvider.get());
    printPowerMonitorDiagnostics(F("Midpoint"), midpointPowerProvider.get());
}

static void printPowerCalibrationUsage()
{
    Serial.println(F("POWER CAL usage (leader bench only):"));
    Serial.println(F("  C PWR_SENSE VOLTAGE <packReferenceVolts> <midpointReferenceVolts>"));
    Serial.println(F("  C PWR_SENSE CURRENT <knownAmps>"));
    Serial.println(F("  C PWR_SENSE SHOW"));
    Serial.println(F("  C PWR_SENSE ?"));
}

// The leading 'C' has been consumed. Bare C calibrates the board's actuators;
// C PWR_SENSE calibrates the leader's power monitors without forwarding.
// Invalid numeric references are rejected before calibration is persisted.
static void handleCalibrationCommand(const String& line)
{
    int idx = 0;
    const int len = line.length();
    String tokenStorage[5];
    const char* tokens[5];
    size_t tokenCount = 0;
    while (tokenCount < 5)
    {
        tokenStorage[tokenCount] = nextTok(line, idx, len);
        if (tokenStorage[tokenCount].length() == 0)
            break;
        tokens[tokenCount] = tokenStorage[tokenCount].c_str();
        ++tokenCount;
    }

    if (isActuatorCalibrationCommand(tokenCount, tokens))
    {
        actuatorManager->startAutoCalibration();
        if (leftSerial) leftSerial->println(CALIBRATION_COMMAND_PREFIX);
        if (rightSerial) rightSerial->println(CALIBRATION_COMMAND_PREFIX);
        return;
    }

    PowerCalibrationCommand command = {
        PowerCalibrationAction::Invalid, 0.0f, 0.0f};
    if (!parsePowerCalibrationCommand(tokenCount, tokens, command))
    {
        Serial.println(F("POWER CAL: invalid command; no write."));
        printPowerCalibrationUsage();
        return;
    }

    if (command.action == PowerCalibrationAction::ShowCalibration)
    {
        printPowerCalibration();
        return;
    }
    if (command.action == PowerCalibrationAction::ShowHelp)
    {
        printPowerCalibrationUsage();
        return;
    }

    // Pack shunt calibration requires only the pack monitor.
    if (!packPowerProvider.get().isUp())
    {
        Serial.println(F("POWER CAL: Pack monitor offline; aborting (no write)."));
        return;
    }

    if (command.action == PowerCalibrationAction::CalibrateVoltageOffsets)
    {
        if (!midpointPowerProvider.get().isUp())
        {
            Serial.println(F("POWER CAL: Midpoint offline; voltage calibration needs both; aborting (no write)."));
            return;
        }
        EepromStorage<PowerCalibrationRecord, EEPROM_POWER_CAL_ADDR> storage;
        const PowerCalibration::SaveResult result =
            powerCalibration.captureVoltage(
                storage,
                packPowerProvider.get().readBusVoltage(),
                midpointPowerProvider.get().readBusVoltage(),
                Volts(command.firstReference),
                Volts(command.secondReference));
        if (result == PowerCalibration::SaveResult::InvalidInput)
        {
            Serial.println(F("POWER CAL: invalid reference, reading, or solved offset; aborting (no write)."));
            return;
        }
        if (result == PowerCalibration::SaveResult::VerificationFailed)
        {
            Serial.println(F("POWER CAL: EEPROM verification failed; prior calibration retained."));
            return;
        }
        Serial.println(F("POWER CAL: voltage offsets saved and applied."));
        printPowerCalibration();
        return;
    }

    if (command.action == PowerCalibrationAction::CalibrateCurrentScale)
    {
        // The operator forces a known current through the pack shunt, signed to
        // match the sensor's convention.
        const Amps knownCurrent(command.firstReference);
        const Amps measuredCurrent = packPowerProvider.get().readCurrent();
        EepromStorage<PowerCalibrationRecord, EEPROM_POWER_CAL_ADDR> storage;
        const PowerCalibration::SaveResult result =
            powerCalibration.captureCurrent(
                storage, measuredCurrent, knownCurrent);
        if (result == PowerCalibration::SaveResult::InvalidInput)
        {
            Serial.println(F("POWER CAL: invalid current pair or solved shunt trim; aborting (no write)."));
            return;
        }
        if (result == PowerCalibration::SaveResult::VerificationFailed)
        {
            Serial.println(F("POWER CAL: EEPROM verification failed; prior calibration retained."));
            return;
        }
        Serial.println(F("POWER CAL: Pack current calibration saved and applied."));
        printPowerCalibration();
        return;
    }
}

static void powerMonitorSetup()
{
    const bool isPackMonitorUp = packPowerProvider.get().begin(&Wire);
    Serial.print(F("POWER MONITOR: Pack (INA228 0x"));
    Serial.print(packPowerProvider.get().address(), HEX);
    Serial.println(isPackMonitorUp
        ? F(") online, external shunt calibrated.")
        : F(") init FAILED; BATT fields marked invalid."));

    const bool isMidpointMonitorUp = midpointPowerProvider.get().begin(&Wire);
    Serial.print(F("POWER MONITOR: Midpoint (INA228 0x"));
    Serial.print(midpointPowerProvider.get().address(), HEX);
    Serial.println(isMidpointMonitorUp ? F(") online.") : F(") init FAILED."));

    EepromStorage<PowerCalibrationRecord, EEPROM_POWER_CAL_ADDR> storage;
    Serial.println(powerCalibration.load(storage)
        ? F("POWER CAL: loaded from EEPROM.")
        : F("POWER CAL: none/invalid; running identity trims."));
}

static Volts measureCalibratedPackVoltage(bool &isValid)
{
    packMeasurement = powerCalibration.applyPackCalibration(packPowerProvider.get().measure());
    isValid = isBatteryPackVoltageValid(packMeasurement.voltage.value());
    return packMeasurement.voltage;
}

// Acquire and calibrate both power monitors without writing telemetry.
static void updatePowerMeasurements()
{
    packMeasurement = powerCalibration.applyPackCalibration(packPowerProvider.get().measure());
    midpointMeasurement = powerCalibration.applyMidpointCalibration(midpointPowerProvider.get().measure());
    inferredBattBVoltage = packMeasurement.voltage - midpointMeasurement.voltage;
}

static void imuSetup()
{
    const Lsm6dsoInitializationResult initResult =
        imuSensor.initialize();
    if (initResult != Lsm6dsoInitializationResult::Ok)
    {
        logImuInitFailure(initResult);
        return;
    }

    EepromStorage<ImuCalibrationRecord, EEPROM_IMU_CAL_ADDR> storage;
    logImuCalibrationResult(imuSensor.calibrate(storage, delay));

    Serial.println(F("IMU CAL: LSM6DSO online."));
}

// One line = "ROLE; " + ACT_COUNT segments; allow ~55 chars per segment to avoid truncation.
#define TELEMETRY_LINE_MAX (8 + (ACT_COUNT * 55))

static char leftPartial[TELEMETRY_LINE_MAX];
static char rightPartial[TELEMETRY_LINE_MAX];
static size_t leftPartialPos = 0;
static size_t rightPartialPos = 0;
// Rate-limit overflow reports so sustained garbage without '\n' cannot flood USB.
static unsigned long lastFwdOverflowLogMs[BOARD_ROLE_COUNT] = {0};
static constexpr unsigned long FWD_OVERFLOW_LOG_INTERVAL_MS = 1000;

void updateActuatorStatusFromTelemetry(
    const char *line,
    BoardRole boardRole)
{
    ActuatorStatus status[CONTROLLER_ACTUATOR_COUNT];
    if (!parseActuatorStatus(line, boardRole, status))
        return;

    controllerFreshnessTrackers[boardRole] =
        ControllerFreshnessTracker::seenAt(millis());
    for (const ActuatorStatus &actuatorStatus : status)
        latestActuatorStatus[actuatorStatus.actuatorId] = actuatorStatus;
}

// Forward only complete lines (up to and including \n) from follower serial to mainSerial.
void forwardFullLines(
    HardwareSerial* from,
    HardwareSerial* to,
    char* partial,
    size_t cap,
    size_t* partialPos,
    BoardRole boardRole)
{
    if (!from || !to || !partial || !partialPos) return;
    while (from->available())
    {
        char c = (char)from->read();
        if (c == '\n')
        {
            partial[*partialPos] = '\0';
            if (*partialPos > 0)
            {
                to->println(partial);
                updateActuatorStatusFromTelemetry(partial, boardRole);
            }
            *partialPos = 0;
            continue;
        }
        if (c == '\r')
            continue; // skip \r (part of \r\n); don't treat as line end or we'd send empty line on \n
        if (*partialPos < cap - 1)
            partial[(*partialPos)++] = c;
        else
        {
            // Buffer full before \n: discard rest of line so we don't forward a
            // partial or get stuck, and report the drop on the uplink.
            const unsigned long nowMs = millis();
            if (static_cast<unsigned>(boardRole) < BOARD_ROLE_COUNT &&
                (nowMs - lastFwdOverflowLogMs[boardRole]) >= FWD_OVERFLOW_LOG_INTERVAL_MS)
            {
                lastFwdOverflowLogMs[boardRole] = nowMs;
                to->print(F("ERR FWD "));
                to->print(boardRoleLabel(boardRole));
                to->print(F(": line overflow (>"));
                to->print(static_cast<unsigned>(cap - 1));
                to->println(F(" B), discarded"));
            }
            while (from->available())
            {
                char d = (char)from->read();
                if (d == '\n' || d == '\r') break;
            }
            *partialPos = 0;
        }
    }
}

void determineRole()
{
    pinMode(LED_BUILTIN, OUTPUT);
    SERIAL_LEFT.begin(BAUD_RATE);
    SERIAL_RIGHT.begin(BAUD_RATE);

    const bool isI2cHost = hasFrontImu();
    BoardRoleElectionState electionState;
    BoardRoleElectionStatus status = BoardRoleElectionStatus::InProgress;

    while (status == BoardRoleElectionStatus::InProgress)
    {
        status = boardRoleElectionStepOnce(
            electionState, isI2cHost, Serial, SERIAL_LEFT, SERIAL_RIGHT);
    }

    if (status == BoardRoleElectionStatus::FollowerLeft)
    {
        currentRole = ROLE_LEFT;
        instantiateActuatorsForRole(currentRole);
        mainSerial = &SERIAL_LEFT;
        return;
    }
    if (status == BoardRoleElectionStatus::FollowerRight)
    {
        currentRole = ROLE_RIGHT;
        instantiateActuatorsForRole(currentRole);
        mainSerial = &SERIAL_RIGHT;
        return;
    }
    if (status == BoardRoleElectionStatus::LeaderFront)
    {
        currentRole = ROLE_FRONT;
        instantiateActuatorsForRole(currentRole);
        mainSerial = &Serial;
        leftSerial = &SERIAL_LEFT;
        rightSerial = &SERIAL_RIGHT;
        return;
    }

    // Timeout: no both-sync, default to front actuators but report UNKNOWN.
    currentRole = ROLE_UNKNOWN;
    instantiateActuatorsForRole(currentRole);
    mainSerial = &Serial;
    leftSerial = electionState.hasSyncFromLeft ? &SERIAL_LEFT : nullptr;
    rightSerial = electionState.hasSyncFromRight ? &SERIAL_RIGHT : nullptr;
}

void setup()
{
    Serial.begin(BAUD_RATE);
    determineRole();

    actuatorManager->initAll();
    hallHwInit();
    actuatorManager->loadCalibration();

    if (currentRole == ROLE_FRONT || currentRole == ROLE_UNKNOWN)
    {
        pinMode(ORIN_PWR_PIN, OUTPUT);
        pinMode(STATUS_LED_PIN, OUTPUT);
        digitalWrite(STATUS_LED_PIN, LOW);

        EepromStorage<PowerSafetyLatchRecord, EEPROM_POWER_SAFETY_ADDR> storage;
        const PowerSafetyLatchLoadResult latchLoadResult =
            powerSafetyController.loadPowerSafetyStateFromLatch(
                storage, millis());
        writeOrinPowerEnabledToPin(
            powerSafetyController.isOrinPowerCommandedOn());

        if (latchLoadResult == PowerSafetyLatchLoadResult::Corrupt)
            Serial.println(F("POWER SAFETY: corrupt EEPROM; failing safe."));
        else if (!powerSafetyController.isOrinPowerCommandedOn())
            Serial.println(F("POWER SAFETY: restored shutdown latch."));

        imuSetup();
        powerMonitorSetup();
        if (!oledRenderer.initialize())
            Serial.println(F("OLED: initialization failed at 0x3D."));
        recheckPackAfterLatchedBoot();
    }

    Serial.print("Krabby Ready ");
    Serial.print(boardPinRevisionLabel());
    Serial.print(". ");
    Serial.println(boardActuators[0]->getName());
}

// Read lines from a follower serial until one starts with "VER "; discard telemetry lines.
static String readVerLine(HardwareSerial* port, unsigned long timeout_ms)
{
    unsigned long deadline = millis() + timeout_ms;
    String line = "";
    while (millis() < deadline)
    {
        if (!port->available()) continue;
        char c = (char)port->read();
        if (c == '\n')
        {
            if (line.startsWith("VER ")) return line;
            line = "";
            continue;
        }
        if (c != '\r') line += c;
        if (line.length() > 128) line = ""; // guard against runaway
    }
    return "";
}

// Parse a per-board VER reply: "VER <version> <branch> <commit>"
static void parseVerToken(const String& reply, String& ver, String& branch, String& commit)
{
    ver = "-"; branch = "-"; commit = "-";
    if (!reply.startsWith("VER ")) return;
    String rest = reply.substring(4);
    int sp1 = rest.indexOf(' ');
    if (sp1 < 0) { ver = rest; return; }
    ver = rest.substring(0, sp1);
    rest = rest.substring(sp1 + 1);
    int sp2 = rest.indexOf(' ');
    if (sp2 < 0) { branch = rest; return; }
    branch = rest.substring(0, sp2);
    commit = rest.substring(sp2 + 1);
    commit.trim();
}

static void writeOrinPowerEnabledToPin(bool isPowerEnabled)
{
    const bool pinIsHigh =
        isPowerEnabled == IS_ORIN_POWER_ACTIVE_HIGH;
    digitalWrite(ORIN_PWR_PIN, pinIsHigh ? HIGH : LOW);
}

static void holdAllActuatorsAcrossBoards()
{
    if (actuatorManager) actuatorManager->holdAll();
    if (leftSerial) leftSerial->println("H");
    if (rightSerial) rightSerial->println("H");
}

static void requestBellyDownParking()
{
    // TODO: Implement after the actuator lifecycle supports safe parking.
}

static void updatePowerSafetyDisplay(
    const PowerSafetyController &controller,
    Volts packVoltage,
    bool isPackVoltageValid)
{
    const bool blank = !isPackVoltageValid ||
        controller.lastPackVoltageRegion() == PackVoltageRegion::HardCut;
    DisplayFrame frame;
    frame.powerSafetyMode = blank ? PowerSafetyDisplayMode::Blank
        : controller.state() == PowerSafetyState::OverVoltageLockout
            ? PowerSafetyDisplayMode::OverVoltage : PowerSafetyDisplayMode::LowBattery;
    frame.packVoltage = packVoltage;
    oledRenderer.render(frame);
}

static void servicePowerSafetySerial()
{
    if (!mainSerial) return;
    while (mainSerial->available())
    {
        String line = mainSerial->readStringUntil('\n');
        if (isShutdownAckLine(line.c_str()))
            powerSafetyController.acceptShutdownAckIfExpected(millis());
        else if (line.indexOf(SYNC_TOKEN) >= 0)
            mainSerial->println(SYNC_TOKEN);
    }
}

static void showPowerSafetyLedAndScreen(
    PowerSafetyController &controller, uint32_t now)
{
    controller.setStatusLed(true);
    powerStatusLedToggleTimer.restart(now);
    powerSafetyDisplayRefreshTimer.restart(now);
    digitalWrite(STATUS_LED_PIN, HIGH);
    updatePowerSafetyDisplay(
        controller,
        controller.lastPackVoltage(),
        controller.isLastPackReadingValid());
}

static void refreshPowerSafetyLedAndScreen(
    PowerSafetyController &controller,
    Volts packVoltage, bool isValid, uint32_t now)
{
    if (powerStatusLedToggleTimer.isExpired(now))
    {
        powerStatusLedToggleTimer.restart(now);
        controller.setStatusLed(!controller.isStatusLedOn());
        digitalWrite(
            STATUS_LED_PIN, controller.isStatusLedOn() ? HIGH : LOW);
    }
    if (powerSafetyDisplayRefreshTimer.isExpired(now))
    {
        powerSafetyDisplayRefreshTimer.restart(now);
        updatePowerSafetyDisplay(
            controller,
            packVoltage,
            isValid);
    }
}

static void printPowerMessageHeader(Print &out, PowerMessageType type)
{
    out.print(F(POWER_MSG_PREFIX));
    out.print(' ');
    out.print(POWER_MSG_SCHEMA);
    out.print(' ');
    out.print(powerMessageTypeToken(type));
}

static void emitPowerMessage(Print &out, PoweringDownReason reason)
{
    printPowerMessageHeader(out, PowerMessageType::PoweringDown);
    out.print(' ');
    out.print(powerReasonToken(reason));
    out.println();
}

static void emitPowerMessage(Print &out, EmergencyShutdownReason reason)
{
    printPowerMessageHeader(out, PowerMessageType::EmergencyShutdown);
    out.print(' ');
    out.print(powerReasonToken(reason));
    out.println();
}

static void emitPowerMessage(Print &out, ResumingReason reason)
{
    printPowerMessageHeader(out, PowerMessageType::Resuming);
    out.print(' ');
    out.print(powerReasonToken(reason));
    out.println();
}

using PowerSafetyStorage =
    EepromStorage<PowerSafetyLatchRecord, EEPROM_POWER_SAFETY_ADDR>;

static void beginSoftCutShutdown(
    PowerSafetyController &controller, uint32_t now)
{
    PowerSafetyStorage storage;
    const PowerSafetyTransitionResult result =
        controller.enterPoweringDown(storage);
    if (result == PowerSafetyTransitionResult::Rejected)
        return;
    logPowerSafetyTransitionResult(result);
    if (mainSerial)
    {
        Serial.println(F("POWER SAFETY: pack below soft cut; powering down."));
        emitPowerMessage(*mainSerial, PoweringDownReason::UnderVoltageSoft);
    }
    requestBellyDownParking();
    holdAllActuatorsAcrossBoards();
    controller.armOrinCutoff(now);
}

static void beginHardCutShutdown(
    PowerSafetyController &controller, uint32_t now)
{
    PowerSafetyStorage storage;
    const PowerSafetyTransitionResult result =
        controller.enterSleep(storage, now);
    if (result == PowerSafetyTransitionResult::Rejected)
        return;
    logPowerSafetyTransitionResult(result);
    holdAllActuatorsAcrossBoards();
    // No park and no ACK wait, but the Orin still gets the cutoff window to halt.
    if (mainSerial)
    {
        Serial.println(F("POWER SAFETY: pack below hard cut; emergency shutdown."));
        emitPowerMessage(*mainSerial, EmergencyShutdownReason::HardCut);
    }
    controller.armOrinCutoffIfNeeded(now);
    showPowerSafetyLedAndScreen(controller, now);
}

static void cutPowerForOverVoltage(
    PowerSafetyController &controller, uint32_t now)
{
    PowerSafetyStorage storage;
    const PowerSafetyTransitionResult result =
        controller.enterOverVoltageLockout(storage);
    if (result == PowerSafetyTransitionResult::Rejected)
        return;
    logPowerSafetyTransitionResult(result);
    holdAllActuatorsAcrossBoards();
    if (mainSerial)
    {
        Serial.println(F("POWER SAFETY: pack over voltage; emergency shutdown."));
        emitPowerMessage(*mainSerial, EmergencyShutdownReason::OverVoltage);
    }
    writeOrinPowerEnabledToPin(false);
    controller.markOrinPowerCut();
    showPowerSafetyLedAndScreen(controller, now);
}

static void completeShutdown(
    PowerSafetyController &controller, uint32_t now)
{
    PowerSafetyStorage storage;
    const PowerSafetyTransitionResult result =
        controller.completeShutdown(storage, now);
    if (result == PowerSafetyTransitionResult::Rejected)
        return;
    logPowerSafetyTransitionResult(result);
    writeOrinPowerEnabledToPin(false);
    controller.markOrinPowerCut();
    holdAllActuatorsAcrossBoards();
    showPowerSafetyLedAndScreen(controller, now);
}

static void beginResume(PowerSafetyController &controller)
{
    PowerSafetyStorage storage;
    const PowerSafetyTransitionResult result =
        controller.enterResuming(storage);
    if (result == PowerSafetyTransitionResult::Rejected)
        return;
    logPowerSafetyTransitionResult(result);
    writeOrinPowerEnabledToPin(true);
    controller.markOrinPowerRestored();
    controller.setStatusLed(false);
    digitalWrite(STATUS_LED_PIN, LOW);
    oledRenderer.invalidate();
    if (mainSerial)
    {
        Serial.println(F("POWER SAFETY: pack voltage recovered; resuming."));
        emitPowerMessage(*mainSerial, ResumingReason::VoltageRecovered);
    }
}

static void completeResume(PowerSafetyController &controller)
{
    PowerSafetyStorage storage;
    logPowerSafetyTransitionResult(controller.enterOperating(storage));
}

// TODO: Move execution into PowerSafetyController after the actuator hardware + wire
// boundary is separated from ActuatorManager + arduino.
static void executePowerSafetyAction(
    PowerSafetyController &controller,
    PowerSafetyAction action,
    uint32_t now)
{
    switch (action)
    {
        case PowerSafetyAction::None: return;
        case PowerSafetyAction::BeginSoftCutShutdown: beginSoftCutShutdown(controller, now); return;
        case PowerSafetyAction::BeginHardCutShutdown: beginHardCutShutdown(controller, now); return;
        case PowerSafetyAction::OverVoltageShutdown: cutPowerForOverVoltage(controller, now); return;
        case PowerSafetyAction::CompleteShutdown: completeShutdown(controller, now); return;
        case PowerSafetyAction::BeginResume: beginResume(controller); return;
        case PowerSafetyAction::CompleteResume: completeResume(controller); return;
    }
}

static void recheckPackAfterLatchedBoot()
{
    if (!powerSafetyController.isNormalOperationSuspended())
        return;

    const uint32_t now = millis();
    bool isPackValid = false;
    const Volts packVoltage = measureCalibratedPackVoltage(isPackValid);
    const PowerSafetyAction action =
        powerSafetyController.handlePackReading(
            packVoltage, isPackValid, now);
    executePowerSafetyAction(powerSafetyController, action, now);
    if (powerSafetyController.isNormalOperationSuspended())
        showPowerSafetyLedAndScreen(powerSafetyController, now);
}

void loop()
{
    if ((currentRole == ROLE_FRONT || currentRole == ROLE_UNKNOWN) &&
        powerSafetyController.isNormalOperationSuspended())
    {
        const uint32_t now = millis();
        servicePowerSafetySerial();
        PowerSafetyAction action =
            powerSafetyController.isShutdownCompletionDue(now)
                ? PowerSafetyAction::CompleteShutdown
                : PowerSafetyAction::None;

        if (powerSafetyController.isRecoveryPollDue(now))
        {
            bool isPackValid = false;
            const Volts packVoltage = measureCalibratedPackVoltage(isPackValid);
            action = powerSafetyController.handlePackReading(
                packVoltage, isPackValid, now);
        }

        executePowerSafetyAction(powerSafetyController, action, now);
        if (powerSafetyController.isNormalOperationSuspended())
        {
            refreshPowerSafetyLedAndScreen(
                powerSafetyController,
                powerSafetyController.lastPackVoltage(),
                powerSafetyController.isLastPackReadingValid(),
                now);
        }
        return;
    }

    while (mainSerial->available())
    {
        char cmdType = mainSerial->peek();
        if (cmdType == 'T')
        {
            mainSerial->read();
            String payload = mainSerial->readStringUntil('\n');
            if (!powerSafetyController.shouldBlockActuatorCommands())
            {
                size_t cmdCount = parseCommands(payload, cmdBuf, CMD_BUF_SIZE);
                actuatorManager->applyCommands(cmdBuf, cmdCount);
                if (leftSerial)  { leftSerial->print("T ");  leftSerial->println(payload); }
                if (rightSerial) { rightSerial->print("T "); rightSerial->println(payload); }
            }
        }
        else if (cmdType == 'B')
        {
            mainSerial->read();
            // Read the whole line first; token-by-token reads could spin forever on a truncated line.
            String payload = mainSerial->readStringUntil('\n');
            int i = 0;
            const int len = payload.length();
            while (true)
            {
                String name = nextTok(payload, i, len);
                String pwm = nextTok(payload, i, len);
                if (name.length() == 0 || pwm.length() == 0)
                    break;
                if (!powerSafetyController.shouldBlockActuatorCommands())
                    actuatorManager->handleJog(name, pwm.toInt());
            }
            if (leftSerial && !powerSafetyController.shouldBlockActuatorCommands())  { leftSerial->print("B ");  leftSerial->println(payload); }
            if (rightSerial && !powerSafetyController.shouldBlockActuatorCommands()) { rightSerial->print("B "); rightSerial->println(payload); }
        }
        else if (cmdType == 'J')
        {
            // Host format is J<name> <pwm> (no space after J). Skip any spaces so a
            // legacy "J <name> <pwm>" forward still parses instead of yielding an
            // empty name / pwm 0 (which left followers dead while FRONT still jogged).
            mainSerial->read();
            while (mainSerial->available() && mainSerial->peek() == ' ')
                mainSerial->read();
            String name = mainSerial->readStringUntil(' ');
            int pwm = mainSerial->readStringUntil('\n').toInt();
            if (!powerSafetyController.shouldBlockActuatorCommands())
            {
                actuatorManager->handleJog(name, pwm);
                // Forward in the same J<name> <pwm> shape the host uses.
                if (leftSerial)  { leftSerial->print("J");  leftSerial->print(name);  leftSerial->print(" ");  leftSerial->println(pwm); }
                if (rightSerial) { rightSerial->print("J"); rightSerial->print(name); rightSerial->print(" "); rightSerial->println(pwm); }
            }
        }
        else if (cmdType == 'P')
        {
            String line = mainSerial->readStringUntil('\n');
            if (isShutdownAckLine(line.c_str()))
                powerSafetyController.acceptShutdownAckIfExpected(millis());
        }
        else if (cmdType == 'C')
        {
            mainSerial->read();
            String command = mainSerial->readStringUntil('\n');
            if (!powerSafetyController.shouldBlockActuatorCommands() ||
                command.indexOf("PWR_SENSE") >= 0)
                handleCalibrationCommand(command);
        }
        else if (cmdType == 'H')
        {
            mainSerial->read();
            mainSerial->readStringUntil('\n');
            actuatorManager->holdAll();
            if (leftSerial)  leftSerial->println("H");
            if (rightSerial) rightSerial->println("H");
        }
        else if (cmdType == 'V')
        {
            mainSerial->read();
            mainSerial->readStringUntil('\n');

            if (currentRole == ROLE_LEFT || currentRole == ROLE_RIGHT)
            {
                // Follower: reply with own version on mainSerial (uplink to leader)
                mainSerial->print("VER ");
                mainSerial->print(KRABBY_FW_VERSION);
                mainSerial->print(" ");
                mainSerial->print(KRABBY_FW_BRANCH);
                mainSerial->print(" ");
                mainSerial->println(KRABBY_FW_COMMIT);
            }
            else
            {
                // Leader (FRONT or UNKNOWN): collect follower versions, combine, reply to host
                String lVer = "-", lBranch = "-", lCommit = "-";
                String rVer = "-", rBranch = "-", rCommit = "-";

                if (leftSerial)
                {
                    leftSerial->println("V");
                    String reply = readVerLine(leftSerial, 300);
                    parseVerToken(reply, lVer, lBranch, lCommit);
                }
                if (rightSerial)
                {
                    rightSerial->println("V");
                    String reply = readVerLine(rightSerial, 300);
                    parseVerToken(reply, rVer, rBranch, rCommit);
                }

                mainSerial->print("VER ");
                mainSerial->print(KRABBY_FW_VERSION); mainSerial->print("|"); mainSerial->print(lVer); mainSerial->print("|"); mainSerial->print(rVer);
                mainSerial->print(" ");
                mainSerial->print(KRABBY_FW_BRANCH); mainSerial->print("|"); mainSerial->print(lBranch); mainSerial->print("|"); mainSerial->print(rBranch);
                mainSerial->print(" ");
                mainSerial->print(KRABBY_FW_COMMIT); mainSerial->print("|"); mainSerial->print(lCommit); mainSerial->print("|"); mainSerial->println(rCommit);
            }
        }
        else
        {
            String s = mainSerial->readStringUntil('\n');
            // If leader (or another board) sent SYNC, reply so a restarted leader can discover us
            if (s.indexOf(SYNC_TOKEN) >= 0)
                mainSerial->println(SYNC_TOKEN);
        }
    }

    // Drain follower serial so RX buffers don't overflow (64-byte default drops middle of ~200-byte lines).
    // Only flush once after both drains so we don't block in flush() twice per loop (~35 ms each at 115200).
    forwardFullLines(leftSerial, mainSerial, leftPartial, TELEMETRY_LINE_MAX, &leftPartialPos, ROLE_LEFT);
    forwardFullLines(rightSerial, mainSerial, rightPartial, TELEMETRY_LINE_MAX, &rightPartialPos, ROLE_RIGHT);

    actuatorManager->updateAll();

    if (currentRole == ROLE_FRONT || currentRole == ROLE_UNKNOWN)
    {
        for (size_t i = 0; i < ACT_COUNT; i++)
        {
            const ActuatorStatus status = boardActuators[i]->getStatus();
            latestActuatorStatus[status.actuatorId] = status;
        }

        const uint32_t nowMilliseconds = millis();
        controllerFreshnessTrackers[ROLE_FRONT] =
            ControllerFreshnessTracker::seenAt(nowMilliseconds);

        DisplayFrame displayFrame = buildDisplayFrame(
            currentRole,
            controllerFreshnessTrackers,
            latestActuatorStatus,
            imuMeasurement,
            nowMilliseconds,
            ACTUATOR_CONFIG.pwmDeadband,
            packMeasurement,
            midpointMeasurement,
            inferredBattBVoltage
        );

        const bool isActuatorDisconnected = hasDisconnectedActuator(displayFrame);
        digitalWrite(STATUS_LED_PIN, isActuatorDisconnected ? HIGH : LOW);

        // A full OLED transfer takes ~29 ms; start it after telemetry.
        if (wasTelemetryEmittedOnPreviousLoop &&
            nowMilliseconds - lastOledDrawMilliseconds >= OLED_REDRAW_INTERVAL_MILLISECONDS)
        {
            lastOledDrawMilliseconds = nowMilliseconds;
            oledRenderer.render(displayFrame);
        }
    }

    // Drain again in case bytes arrived during updateAll()
    forwardFullLines(leftSerial, mainSerial, leftPartial, TELEMETRY_LINE_MAX, &leftPartialPos, ROLE_LEFT);
    forwardFullLines(rightSerial, mainSerial, rightPartial, TELEMETRY_LINE_MAX, &rightPartialPos, ROLE_RIGHT);
    mainSerial->flush();

    wasTelemetryEmittedOnPreviousLoop = false;
    const unsigned long telemetryNowMilliseconds = millis();
    if (isTelemetryPollDue(telemetryNowMilliseconds, lastTelemetry))
    {
        wasTelemetryEmittedOnPreviousLoop = true;
        lastTelemetry = telemetryNowMilliseconds;

        if (currentRole == ROLE_FRONT || currentRole == ROLE_UNKNOWN)
        {
            updatePowerMeasurements();
            const PowerSafetyAction action = powerSafetyController.handlePackReading(
                packMeasurement.voltage, isBatteryPackVoltageValid(packMeasurement.voltage.value()), telemetryNowMilliseconds);
            executePowerSafetyAction(powerSafetyController, action, telemetryNowMilliseconds);
        }
        mainSerial->print(boardTelemetryRoleLabel(currentRole));
        mainSerial->print(TELEMETRY_SEGMENT_DELIMITER);
        mainSerial->print(TELEMETRY_FIELD_SEPARATOR);
        actuatorManager->printTelemetry(*mainSerial);

        // Leader appends its sensor segments to its own line only; forwarded
        // LEFT/RIGHT lines pass through forwardFullLines() untouched.
        if (currentRole == ROLE_FRONT || currentRole == ROLE_UNKNOWN)
        {
            imuMeasurement = imuSensor.measure();
            appendImuMeasurement(*mainSerial, imuMeasurement);

            // Assume divergence when either battery cannot be read.
            const bool isDiverged =
                areBatteryVoltagesDiverged(midpointMeasurement.voltage, inferredBattBVoltage);

            appendBatteryTelemetry(*mainSerial, packMeasurement, midpointMeasurement,
                inferredBattBVoltage, isDiverged, static_cast<uint8_t>(powerSafetyController.lastPackVoltageRegion()),
                static_cast<uint8_t>(powerSafetyController.state()));
        }
        mainSerial->println();
        mainSerial->flush();  // ensure full line is sent before next loop (avoids two "LEFT;" in one buffer on host)
    }
}
