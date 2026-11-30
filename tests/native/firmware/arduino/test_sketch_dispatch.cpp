// fw3: the sketch's own serial dispatch, compiled verbatim from arduino.ino
// (cmake/sketch_dispatch_characterization.cmake), against the real
// ActuatorManager, RobotCalibration and calibration command code. Drives the
// keep-alive, a bare C and every command letter (T, B, J, C, H, V on a leader
// and a follower, SYNC and other lines) through the code the boards run, and
// keeps those regions at the sketch gate's 100 % line and branch coverage.

#include "unity.h"
#include "actuator_manager.h"
#include "command.h"
#include "src/actuator/actuator_role_names.h"
#include "src/actuator/calibration_command_dispatch.h"
#include "src/actuator/robot_calibration.h"
#include "src/cli/actuator_calibration_command.h"
#include "version.h"

#include <algorithm>
#include <deque>
#include <string>
#include <vector>

namespace fakeArduino
{
uint32_t now;
int modes[32], digital[32], pwm[32], analog[32];
std::deque<int> readings[32];
std::vector<Event> events;
}
Print Serial;
FakeEEPROM EEPROM;
int32_t g_fakeHallCount[6];
bool g_fakeQuadrature = true;
int32_t hallHwGetEdgeCount(uint8_t slot) { return g_fakeHallCount[slot]; }
bool hallHwHasQuadrature() { return g_fakeQuadrature; }

// A Stream with Arduino's read semantics: readStringUntil returns at the
// terminator, or with what it has once its timeout passes with no more bytes
// (the fake spends the timeout on the clock). available() spends 1 ms when
// nothing is there, so the sketch's VER read loop runs out its timeout.
class HardwareSerial : public Print
{
public:
    std::deque<char> rx;
    unsigned long timeoutMs = 1000;  // Stream's default

    void push(const std::string &text) { rx.insert(rx.end(), text.begin(), text.end()); }
    int available()
    {
        if (rx.empty())
        {
            ++fakeArduino::now;
            return 0;
        }
        return static_cast<int>(rx.size());
    }
    int peek() const { return rx.empty() ? -1 : static_cast<unsigned char>(rx.front()); }
    int read()
    {
        if (rx.empty()) return -1;
        const char c = rx.front();
        rx.pop_front();
        return static_cast<unsigned char>(c);
    }
    void setTimeout(unsigned long ms) { timeoutMs = ms; }
    String readStringUntil(char terminator)
    {
        String text;
        while (!rx.empty())
        {
            const char c = rx.front();
            rx.pop_front();
            if (c == terminator) return text;
            text += c;
        }
        fakeArduino::now += timeoutMs;
        return text;
    }
    void flush() {}
    using Print::println;
    void println(const String &value)
    {
        print(value);
        output += '\n';
    }
    void println(int value)
    {
        print(value);
        output += '\n';
    }
};

// --- The sketch's globals the regions use (declared as arduino.ino does) ---
#define SYNC_TOKEN "SYNC"
BoardRole currentRole = ROLE_UNKNOWN;
ActuatorManager *actuatorManager = nullptr;
HardwareSerial *mainSerial = nullptr;
HardwareSerial *leftSerial = nullptr;
HardwareSerial *rightSerial = nullptr;
RobotCalibration robotCalibration;

// The sketch's SketchRobotCalibrationHooks, line for line (not extracted: its
// branches belong to the robot run's own tests).
class SketchHooks final : public RobotCalibrationHooks
{
public:
    uint32_t nowMs() override { return millis(); }
    CalibrationTextSink &out() override
    {
        usb_.setOutput(mainSerial);
        return usb_;
    }
    const char *localRoleLabel() override { return boardRoleLabel(currentRole); }
    CalibrationTextSink *followerLink(BoardRole role) override
    {
        left_.setOutput(leftSerial);
        right_.setOutput(rightSerial);
        if (role == ROLE_LEFT && leftSerial)
            return &left_;
        if (role == ROLE_RIGHT && rightSerial)
            return &right_;
        return nullptr;
    }
    bool startLocalPass(uint8_t pass, int pwm) override { return actuatorManager->startCalibration(pass, pwm); }
    bool isLocalRunning() override { return actuatorManager->isCalibrating(); }
    LegCalibrationOutcome localOutcome() override { return actuatorManager->calibrationOutcome(); }
    void printLocalFailure(CalibrationTextSink &out) override { actuatorManager->printCalibrationFailure(out); }
    void abortLocal(char cause) override { actuatorManager->abortCalibration(cause); }
    void stopLocalMotors() override { actuatorManager->holdAll(); }

private:
    PrintCalibrationSink usb_;
    PrintCalibrationSink left_;
    PrintCalibrationSink right_;
};
SketchHooks robotCalibrationHooks;

#include "calibration_hooks.inc"
#include "command_buffer.inc"

// C PWR_SENSE ...: the tail of handleCalibrationCommand (bench-only power
// calibration) is not compiled here; this stub records what reached it.
static std::vector<std::string> g_powerTail;
static void powerCalibrationTail(size_t tokenCount, const char *const *tokens)
{
    for (size_t i = 0; i < tokenCount; ++i) g_powerTail.push_back(tokens[i]);
}

#include "handle_calibration_head.inc"
    powerCalibrationTail(tokenCount, tokens);
}

#include "version_query.inc"

// loop()'s command dispatch.
static void dispatchPendingCommands()
{
#include "dispatch_loop.inc"
}

namespace
{

using namespace fakeArduino;

HardwareSerial g_usb;
HardwareSerial g_left;
HardwareSerial g_right;
LinearActuator *g_acts[6] = {};

void freeBoard()
{
    delete actuatorManager;
    actuatorManager = nullptr;
    for (LinearActuator *&a : g_acts)
    {
        delete a;
        a = nullptr;
    }
}

// One board as the sketch's setup() leaves it: its role's six joints, its
// command port (and, on a leader, its follower links), the AVR Stream
// timeout setCalibrationOutput sets.
void boot(BoardRole role, bool links)
{
    freeBoard();
    const char *const *names = actuatorNamesForRole(role);
    for (int j = 0; j < 6; ++j)
        g_acts[j] = new LinearActuator(names[j], 5 * j, 5 * j + 1, 5 * j + 2, 5 * j + 3, 5 * j + 4,
                                       static_cast<int8_t>(j));
    actuatorManager = new ActuatorManager(g_acts, 6);
    currentRole = role;
    g_usb = HardwareSerial();
    g_left = HardwareSerial();
    g_right = HardwareSerial();
    mainSerial = &g_usb;
    leftSerial = links ? &g_left : nullptr;
    rightSerial = links ? &g_right : nullptr;
    g_usb.setTimeout(ACTUATOR_SERIAL_LINE_TIMEOUT_MS);
    actuatorManager->setCalibrationOutput(&g_usb, role);
    actuatorManager->initAll();
    robotCalibration = RobotCalibration();
    g_powerTail.clear();
    g_usb.output.clear();
}

// Hall joint j homed at count 0 over [lo, hi].
void makeReadyHall(int j, int lo, int hi)
{
    g_fakeHallCount[j] = 0;
    LinearActuator &a = *g_acts[j];
    a.setSensor(JointSensor::Hall);
    a.setHome();
    a.minStop = lo;
    a.maxStop = hi;
    a.encFlags |= ACTUATOR_FLAG_LIMITS_VALID;
}

// The followers' SENS lines as the leader forwards them (a quadrature
// leader's robot run needs one from each linked follower).
void seeFollowerSens()
{
    noteFollowerLine(ROLE_LEFT, "SENS LEFT RLHY:? RLHL:E RLKL:E MLHY:? MLHL:E MLKL:E");
    noteFollowerLine(ROLE_RIGHT, "SENS RIGHT RRHY:? RRHL:E RRKL:E MRHY:? MRHL:E MRKL:E");
}

void send(const char *wire)
{
    g_usb.push(wire);
    dispatchPendingCommands();
}

// ms of 10 ms loop passes: dispatch, updateAll, the robot run.
void runLoop(uint32_t ms)
{
    for (uint32_t elapsed = 0; elapsed < ms; elapsed += 10)
    {
        now += 10;
        dispatchPendingCommands();
        actuatorManager->updateAll();
        robotCalibration.update(robotCalibrationHooks);
    }
}

size_t countOf(const std::string &text, const char *needle)
{
    size_t found = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++found;
    return found;
}

bool contains(const std::string &text, const char *needle) { return text.find(needle) != std::string::npos; }

}  // namespace

void setUp()
{
    now = 50000;
    std::fill_n(modes, 32, INPUT);
    std::fill_n(digital, 32, LOW);
    std::fill_n(pwm, 32, 0);
    std::fill_n(analog, 32, 500);
    for (auto &queue : readings) queue.clear();
    events.clear();
    Serial.output.clear();
    EEPROM = FakeEEPROM();
    std::fill_n(g_fakeHallCount, 6, 0);
    g_fakeQuadrature = true;
}

void tearDown() { freeBoard(); }

// Item 2 through the sketch: `C KA` reaches handleCalibrationCommand, feeds
// the watchdog, is relayed to both followers and answers nothing; a jog the
// keep-alive covers runs on; silence trips the watchdog; H re-arms it. A bare
// C starts the robot run, a C KA does not stop it, an H does.
static void test_keep_alive_and_bare_c_through_the_sketch()
{
    boot(ROLE_FRONT, true);
    send("JFLHL 80\n");
    TEST_ASSERT_EQUAL_INT(80, g_acts[1]->currentPwm);
    TEST_ASSERT_EQUAL_STRING("JFLHL 80\n", g_left.output.c_str());
    TEST_ASSERT_EQUAL_STRING("JFLHL 80\n", g_right.output.c_str());
    g_left.output.clear();
    g_right.output.clear();

    for (int i = 0; i < 30; ++i)
    {
        g_usb.push("C KA\n");
        runLoop(HOST_WATCHDOG_KEEPALIVE_PERIOD_MS);
    }
    TEST_ASSERT_FALSE(actuatorManager->isWatchdogStopped());
    TEST_ASSERT_EQUAL_INT(80, g_acts[1]->currentPwm);
    TEST_ASSERT_EQUAL_UINT(30, countOf(g_left.output, "C KA\n"));
    TEST_ASSERT_EQUAL_UINT(30, countOf(g_right.output, "C KA\n"));
    TEST_ASSERT_FALSE(contains(g_usb.output, "CAL "));  // the keep-alive answers nothing
    TEST_ASSERT_FALSE(contains(g_usb.output, "ERR"));

    g_left.output.clear();
    g_right.output.clear();
    runLoop(HOST_WATCHDOG_TIMEOUT_MS + 50);
    TEST_ASSERT_TRUE(actuatorManager->isWatchdogStopped());
    TEST_ASSERT_EQUAL_INT(0, g_acts[1]->currentPwm);
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR WDOG FRONT no host command for "));
    TEST_ASSERT_EQUAL_STRING("H\n", g_left.output.c_str());  // the trip stops the followers too
    TEST_ASSERT_EQUAL_STRING("H\n", g_right.output.c_str());
    // Latched, FRONT refuses T and jogs whole, and the lines it forwards
    // reach the followers as the rest of an H line (review F-1).
    g_left.output.clear();
    send("T RLHL 0.5\n");
    send("JRLKL 90\n");
    send("B MLHL 60\n");
    TEST_ASSERT_EQUAL_STRING("HT  RLHL 0.5\nHJRLKL 90\nHB  MLHL 60\n", g_left.output.c_str());
    send("H\n");
    TEST_ASSERT_FALSE(actuatorManager->isWatchdogStopped());
    TEST_ASSERT_TRUE(contains(g_left.output, "H\n"));

    g_usb.output.clear();
    seeFollowerSens();
    send("C\n");
    TEST_ASSERT_TRUE(robotCalibration.isActive());
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "CAL ROBOT START pwm=128 passes=SEEK,SWEEP legs=FL,FR,RL,ML,RR,MR\n"),
                             g_usb.output.c_str());
    send("C KA\n");
    TEST_ASSERT_TRUE(robotCalibration.isActive());
    TEST_ASSERT_FALSE(contains(g_usb.output, "ABORTED"));
    send("H\n");
    TEST_ASSERT_FALSE(robotCalibration.isActive());
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "CAL ROBOT ABORTED H\n"), g_usb.output.c_str());
}

// Item 2 and the readStringUntil timeout: a T line cut short on the leader
// ("0.48" read as "0.4" when the rest came 100 ms late) is refused there, and
// the line the sketch then forwards reaches each follower as the rest of an H
// line: the follower holds, and nothing applies 0.4. The late rest ("8") is
// discarded as an unknown line.
static void test_cut_short_t_is_never_applied_on_any_board()
{
    boot(ROLE_FRONT, true);
    makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
    send("T FLHL 0.5\n");
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_STRING("T  FLHL 0.5\n", g_left.output.c_str());
    g_left.output.clear();
    g_right.output.clear();

    g_usb.push("T FLHL 0.5 RLHL 0.4");  // "8\n" comes after the timeout
    dispatchPendingCommands();
    TEST_ASSERT_FALSE(g_acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_STRING("ERR T refused (line cut short): send each line in one write\n", g_usb.output.c_str());
    const std::string toLeft = g_left.output;
    TEST_ASSERT_EQUAL_STRING("HT  FLHL 0.5 RLHL 0.4\n", toLeft.c_str());
    TEST_ASSERT_EQUAL_STRING("HT  FLHL 0.5 RLHL 0.4\n", g_right.output.c_str());
    g_usb.output.clear();
    send("8\n");
    TEST_ASSERT_FALSE(g_acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_STRING("", g_usb.output.c_str());

    // LEFT, holding RLHL at 0.48, gets what FRONT forwarded.
    boot(ROLE_LEFT, false);
    makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
    g_fakeHallCount[1] = -513;  // at 0.48 of its range
    send("T  RLHL 0.48\n");
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);
    const int held = g_acts[1]->currentTarget;
    send(toLeft.c_str());
    TEST_ASSERT_FALSE(g_acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_INT(held, g_acts[1]->currentTarget);  // never moved to 0.4's target
    runLoop(100);
    TEST_ASSERT_FALSE(g_acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_INT(0, g_acts[1]->currentPwm);
}

// A follower: T, B, J and H apply and are never forwarded (no links); C KA
// and C WDOG; V answers its own version; SYNC is echoed; other lines dropped.
static void test_follower_commands_through_the_sketch()
{
    boot(ROLE_LEFT, false);
    makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
    send("C KA\n");
    TEST_ASSERT_EQUAL_UINT32(now, actuatorManager->hostWatchdog().lastFedMs() + 1);  // + available()'s 1 ms
    TEST_ASSERT_EQUAL_STRING("", g_usb.output.c_str());
    send("C WDOG\n");
    TEST_ASSERT_EQUAL_STRING("WDOG LEFT on timeout_ms=750 state=idle cal=on fw=dev-local pins=REV3\n",
                             g_usb.output.c_str());
    g_usb.output.clear();

    send("T RLHL 0.5\n");
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);
    send("B RLKL 60 MLHL -70\n");
    TEST_ASSERT_EQUAL_INT(60, g_acts[2]->currentPwm);
    TEST_ASSERT_EQUAL_INT(-70, g_acts[4]->currentPwm);
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);  // a jog of other joints leaves RLHL's target
    send("B MLKL\n");  // a name without its PWM ends the pairs
    TEST_ASSERT_EQUAL_INT(0, g_acts[5]->currentPwm);
    send("B\n");
    send("JMLKL 55\n");
    TEST_ASSERT_EQUAL_INT(55, g_acts[5]->currentPwm);
    send("H\n");
    for (int j = 0; j < 6; ++j) TEST_ASSERT_EQUAL_INT(0, g_acts[j]->currentPwm);

    send("V\n");
    TEST_ASSERT_EQUAL_STRING("VER dev-local dev-local dev-local-REV3\n", g_usb.output.c_str());
    g_usb.output.clear();
    send("SYNC\n");
    TEST_ASSERT_EQUAL_STRING("SYNC\n", g_usb.output.c_str());
    g_usb.output.clear();
    send("ROLE:LEFT\n");
    TEST_ASSERT_EQUAL_STRING("", g_usb.output.c_str());

    boot(ROLE_RIGHT, false);
    send("V\n");
    TEST_ASSERT_EQUAL_STRING("VER dev-local dev-local dev-local-REV3\n", g_usb.output.c_str());
}

// The leader forwards T, B, J (also the legacy "J <name>" form, and a bare J
// at the end of the input) and H to both links.
static void test_leader_forwards_through_the_sketch()
{
    boot(ROLE_FRONT, true);
    send("B FLKL 60\n");
    TEST_ASSERT_EQUAL_INT(60, g_acts[2]->currentPwm);
    TEST_ASSERT_EQUAL_STRING("B  FLKL 60\n", g_left.output.c_str());
    TEST_ASSERT_EQUAL_STRING("B  FLKL 60\n", g_right.output.c_str());
    send("J FRKL -45\n");
    TEST_ASSERT_EQUAL_INT(-45, g_acts[5]->currentPwm);
    TEST_ASSERT_TRUE(contains(g_left.output, "JFRKL -45\n"));
    g_usb.push("J");
    dispatchPendingCommands();
    TEST_ASSERT_TRUE(contains(g_right.output, "J 0\n"));
    send("H\n");
    TEST_ASSERT_TRUE(contains(g_left.output, "H\n"));
    TEST_ASSERT_TRUE(contains(g_right.output, "H\n"));
    TEST_ASSERT_EQUAL_INT(0, g_acts[5]->currentPwm);
}

// V on the leader: each follower is asked, CAL lines met on the way are
// passed to the host and the robot run, and each VER reply is split into its
// tokens ("-" for a follower that never answers, or answers in part).
// While a robot run is active the followers are not asked.
static void test_leader_version_query_through_the_sketch()
{
    boot(ROLE_FRONT, true);
    g_left.push("CAL LEFT PASS_DONE SEEK\r\nnoise\nVER v1 b1 c1 \n");
    g_right.push(std::string(130, 'x') + "\n");
    send("V\n");
    TEST_ASSERT_EQUAL_STRING("V\n", g_left.output.c_str());
    TEST_ASSERT_EQUAL_STRING("V\n", g_right.output.c_str());
    TEST_ASSERT_EQUAL_STRING("CAL LEFT PASS_DONE SEEK\n"
                             "VER dev-local|v1|- dev-local|b1|- dev-local-REV3|c1|-\n",
                             g_usb.output.c_str());
    g_usb.output.clear();

    g_left.push("VER onlyver\n");
    g_right.push("VER v2 b2\n");
    send("V\n");
    TEST_ASSERT_EQUAL_STRING("VER dev-local|onlyver|v2 dev-local|-|b2 dev-local-REV3|-|-\n", g_usb.output.c_str());

    seeFollowerSens();
    send("C\n");
    TEST_ASSERT_TRUE(robotCalibration.isActive());
    g_left.output.clear();
    g_right.output.clear();
    g_usb.output.clear();
    send("V\n");
    TEST_ASSERT_EQUAL_STRING("", g_left.output.c_str());
    TEST_ASSERT_EQUAL_STRING("", g_right.output.c_str());
    TEST_ASSERT_EQUAL_STRING("VER dev-local|-|- dev-local|-|- dev-local-REV3|-|-\n", g_usb.output.c_str());
    send("H\n");

    // A single leader on the bench (no links) answers for itself.
    boot(ROLE_UNKNOWN, false);
    send("V\n");
    TEST_ASSERT_EQUAL_STRING("VER dev-local|-|- dev-local|-|- dev-local-REV3|-|-\n", g_usb.output.c_str());
}

// handleCalibrationCommand's tokens: at most five are read; C PWR_SENSE goes
// to the power calibration tail; anything else to the actuator dispatch.
static void test_calibration_command_tokens_through_the_sketch()
{
    boot(ROLE_FRONT, true);
    send("C one two three four five six\n");
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm]"),
                             g_usb.output.c_str());
    TEST_ASSERT_TRUE(g_powerTail.empty());
    g_usb.output.clear();
    send("C PWR_SENSE SHOW\n");
    TEST_ASSERT_EQUAL_UINT(2, g_powerTail.size());
    TEST_ASSERT_EQUAL_STRING("PWR_SENSE", g_powerTail[0].c_str());
    TEST_ASSERT_EQUAL_STRING("SHOW", g_powerTail[1].c_str());
    TEST_ASSERT_EQUAL_STRING("", g_usb.output.c_str());
    seeFollowerSens();
    send("C FL,RR SEEK 120\n");
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "CAL ROBOT START pwm=120 passes=SEEK legs=FL,RR\n"),
                             g_usb.output.c_str());
    send("H\n");
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(test_keep_alive_and_bare_c_through_the_sketch);
    RUN_TEST(test_cut_short_t_is_never_applied_on_any_board);
    RUN_TEST(test_follower_commands_through_the_sketch);
    RUN_TEST(test_leader_forwards_through_the_sketch);
    RUN_TEST(test_leader_version_query_through_the_sketch);
    RUN_TEST(test_calibration_command_tokens_through_the_sketch);
    return UNITY_END();
}
