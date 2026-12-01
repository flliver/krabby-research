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

// A Stream with Arduino's read semantics, byte-timed: each byte arrives at its
// own time (push: now; pushTyped: one every gapMs). readStringUntil returns at
// the terminator, or with what it has once no byte comes for the timeout
// (Stream's per-byte timeout; the fake spends that wait on the clock).
// available() spends 1 ms when nothing has arrived, so the sketch's VER read
// loop runs out its timeout.
class HardwareSerial : public Print
{
public:
    std::deque<std::pair<uint32_t, char>> rx;  // (arrival ms, byte)
    unsigned long timeoutMs = 1000;            // Stream's default

    void push(const std::string &text)
    {
        for (char c : text) rx.push_back(std::make_pair(fakeArduino::now, c));
    }
    // The bytes of text, one every gapMs from now, as a terminator sending
    // each keystroke (or a line split by a USB stall when gapMs is used once).
    void pushTyped(const std::string &text, uint32_t gapMs)
    {
        uint32_t at = fakeArduino::now;
        for (char c : text)
        {
            rx.push_back(std::make_pair(at, c));
            at += gapMs;
        }
    }
    // text now, then rest after gapMs.
    void pushSplit(const std::string &text, uint32_t gapMs, const std::string &rest)
    {
        push(text);
        for (char c : rest) rx.push_back(std::make_pair(fakeArduino::now + gapMs, c));
    }
    bool arrived() const { return !rx.empty() && static_cast<int32_t>(fakeArduino::now - rx.front().first) >= 0; }
    int available()
    {
        if (!arrived())
        {
            ++fakeArduino::now;
            return 0;
        }
        int count = 0;
        for (const auto &entry : rx)
            if (static_cast<int32_t>(fakeArduino::now - entry.first) >= 0) ++count;
        return count;
    }
    int peek() const { return arrived() ? static_cast<unsigned char>(rx.front().second) : -1; }
    int read()
    {
        if (!arrived()) return -1;
        const char c = rx.front().second;
        rx.pop_front();
        return static_cast<unsigned char>(c);
    }
    void setTimeout(unsigned long ms) { timeoutMs = ms; }
    String readStringUntil(char terminator)
    {
        String text;
        for (;;)
        {
            if (rx.empty())
            {
                fakeArduino::now += timeoutMs;
                return text;
            }
            const uint32_t at = rx.front().first;
            if (static_cast<int32_t>(at - fakeArduino::now) > 0)
            {
                if (at - fakeArduino::now >= timeoutMs)
                {
                    fakeArduino::now += timeoutMs;
                    return text;
                }
                fakeArduino::now = at;
            }
            const char c = rx.front().second;
            rx.pop_front();
            if (c == terminator) return text;
            text += c;
        }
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
    actuatorManager->updateAll();  // the first loop pass (stamps the loop activity)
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
    resetLoopActivity();  // each test boots its own boards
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

bool anyJointMoving()
{
    for (int j = 0; j < 6; ++j)
        if (g_acts[j]->currentPwm != 0 || g_acts[j]->hasTarget) return true;
    return false;
}

// Host review round 2, A1: a terminal that sends each keystroke (one byte
// every 150 ms) cuts every line at the 100 ms Stream timeout. Nothing it
// types moves anything: a C is refused whole and starts nothing (a typed
// "C WDOG" used to run the whole robot), a T or J is refused and stops the
// board and holds the followers, a B cut before its first pair applies
// nothing. Only the H letters met inside names hold, which stops.
static void test_typed_lines_never_move_anything()
{
    for (const char *line : {"C WDOG\n", "C KA\n", "C FL SEEK 150\n", "C\n", "T FLHL 0.5\n", "JFLKL 100\n",
                             "J FLKL -100\n", "B FLKL 60\n"})
    {
        boot(ROLE_FRONT, true);
        makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
        seeFollowerSens();
        runLoop(50);
        g_usb.output.clear();
        g_left.output.clear();
        const std::string text(line);
        g_usb.pushTyped(text, 150);
        for (uint32_t t = 0; t < 150 * text.size() + 300; t += 10)
        {
            runLoop(10);
            TEST_ASSERT_FALSE_MESSAGE(anyJointMoving(), line);
            TEST_ASSERT_FALSE_MESSAGE(robotCalibration.isActive(), line);
        }
        TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "CAL ROBOT START"), line);
        TEST_ASSERT_FALSE_MESSAGE(contains(g_left.output, "C "), line);  // no C relayed
        if (text[0] == 'C')
            TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR C refused (line cut short): send each line in one write\n"),
                                     (std::string(line) + g_usb.output).c_str());
        if (text[0] == 'T')
            TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR T refused (line cut short)"), line);
        if (text[0] == 'J')
            TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR J refused (line cut short)"), line);
        if (text[0] != 'C' && text[0] != 'B')
            TEST_ASSERT_TRUE_MESSAGE(g_left.output.rfind("H", 0) == 0, (std::string(line) + g_left.output).c_str());
    }
}

// Host review round 2, A1: a line split by a stall of 100 ms or more is
// refused whole: a cut stop line ("B FLHL 0 FLK" + "L 0") stops every joint
// (FLKL no longer jogs on), a cut "JFLKL 10" + "0" jogs nothing, a cut C
// starts nothing, a T cut before its last pair sets nothing. Lines whose
// bytes came closer together (90 ms for T, J, B; 50 ms for C) are applied.
static void test_split_lines_are_refused_whole()
{
    boot(ROLE_FRONT, true);
    makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
    makeReadyHall(4, 0, CAL_HIP_STROKE_EDGES);
    seeFollowerSens();
    runLoop(50);
    send("JFLKL -100\n");
    TEST_ASSERT_EQUAL_INT(-100, g_acts[2]->currentPwm);
    g_left.output.clear();
    g_usb.output.clear();
    g_usb.pushSplit("B FLHL 0 FLK", 120, "L 0\n");
    runLoop(300);
    TEST_ASSERT_EQUAL_INT(0, g_acts[2]->currentPwm);
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR B refused (line cut short): send each line in one write\n"),
                             g_usb.output.c_str());
    TEST_ASSERT_TRUE_MESSAGE(contains(g_left.output, "HB  FLHL 0 FLK\n"), g_left.output.c_str());

    g_usb.output.clear();
    g_usb.pushSplit("JFLKL 10", 120, "0\n");
    runLoop(300);
    TEST_ASSERT_FALSE(anyJointMoving());
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR J refused (line cut short)"));

    g_usb.output.clear();
    g_usb.pushSplit("C FL", 120, " SEEK 150\n");
    runLoop(300);
    TEST_ASSERT_FALSE(robotCalibration.isActive());
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR C refused (line cut short)"));

    g_usb.output.clear();
    g_usb.pushSplit("T FLHL 0.5 FRHL", 120, " 0.6\n");
    runLoop(300);
    TEST_ASSERT_FALSE(anyJointMoving());
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR T refused (line cut short)"));

    // In time: applied.
    g_usb.output.clear();
    g_usb.pushSplit("T FLHL", 90, " 0.5\n");
    runLoop(200);
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);
    send("H\n");
    g_usb.pushSplit("JFLKL 7", 90, "0\n");
    runLoop(200);
    TEST_ASSERT_EQUAL_INT(70, g_acts[2]->currentPwm);
    send("H\n");
    g_usb.pushSplit("B FLKL", 90, " 60\n");
    runLoop(200);
    TEST_ASSERT_EQUAL_INT(60, g_acts[2]->currentPwm);
    send("H\n");
    runLoop(20);
    g_usb.output.clear();
    g_usb.pushSplit("C FL", 50, " SEEK 150\n");
    runLoop(20);
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "CAL ROBOT START pwm=150 passes=SEEK legs=FL\n"), g_usb.output.c_str());
    send("H\n");
}

// Host review mutants W03, W04, W10: through the sketch's own branches, a T
// stream, a J stream and a B stream each feed the watchdog on their own (one
// line every 350 ms for 5 s against a live target or jog: no trip), and V
// does not (a jog with only V lines for a second trips).
static void test_each_command_letter_feeds_or_not()
{
    struct Feed
    {
        const char *arm;
        const char *line;
    };
    const Feed feeds[] = {
        {"T FLHL 0.5\n", "T FLHL 0.5\n"},
        {"JFLKL 60\n", "JFLKL 60\n"},
        {"B FLKL 60\n", "B FLKL 60\n"},
    };
    for (const Feed &feed : feeds)
    {
        boot(ROLE_FRONT, true);
        makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
        g_fakeHallCount[1] = -534;  // FLHL at 0.5: a live, reached target
        send(feed.arm);
        for (int i = 0; i < 15; ++i)
        {
            runLoop(350);
            send(feed.line);
        }
        TEST_ASSERT_FALSE_MESSAGE(actuatorManager->isWatchdogStopped(), feed.line);
        TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "ERR WDOG"), (std::string(feed.line) + g_usb.output).c_str());
        runLoop(HOST_WATCHDOG_TIMEOUT_MS + 50);
        TEST_ASSERT_TRUE_MESSAGE(actuatorManager->isWatchdogStopped(), feed.line);
    }

    // V does not feed (a follower answers it at once, from its own sketch branch).
    boot(ROLE_LEFT, false);
    send("JRLKL 60\n");
    for (int i = 0; i < 10; ++i)
    {
        runLoop(100);
        send("V\n");
    }
    TEST_ASSERT_TRUE(actuatorManager->isWatchdogStopped());
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR WDOG LEFT no host command for "));
}

// Round-2 review F4, F7: a B stop cut before its first whole pair ("B FLKL" +
// a late " 0") reaches no handleJog; it is judged at the end of its loop pass:
// every joint stopped, the followers sent an H line, ERR B refused. A
// pairless B line read whole is never held against a later jog.
static void test_a_pairless_cut_b_line_is_refused_at_the_end_of_its_pass()
{
    boot(ROLE_FRONT, true);
    send("JFLKL -100\n");
    TEST_ASSERT_EQUAL_INT(-100, g_acts[2]->currentPwm);
    g_left.output.clear();
    g_usb.output.clear();
    g_usb.pushSplit("B FLKL", 120, " 0\n");
    runLoop(300);
    TEST_ASSERT_EQUAL_INT(0, g_acts[2]->currentPwm);
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR B refused (line cut short): send each line in one write\n"),
                             g_usb.output.c_str());
    TEST_ASSERT_TRUE_MESSAGE(contains(g_left.output, "H\n"), g_left.output.c_str());

    send("B\n");
    runLoop(300);
    actuatorManager->handleJog("FLKL", 60);  // a direct jog (the sim's API)
    TEST_ASSERT_EQUAL_INT(60, g_acts[2]->currentPwm);
    actuatorManager->handleJog("FLKL", 0);
}

// Round-2 review F5: a C read before the board's first loop pass finished
// (no loop-activity stamp yet) is judged cut and refused.
static void test_a_c_before_the_first_loop_pass_is_refused()
{
    boot(ROLE_FRONT, true);
    seeFollowerSens();
    resetLoopActivity();
    send("C\n");
    TEST_ASSERT_FALSE(robotCalibration.isActive());
    TEST_ASSERT_TRUE(contains(g_usb.output, "ERR C refused (line cut short)"));
    runLoop(20);
    send("C\n");
    TEST_ASSERT_TRUE(robotCalibration.isActive());
    send("H\n");
}

// Host review round 3, A2: a whole C KA (or C WDOG) dispatched late (a V
// that waited on a silent follower ahead of it in the batch) is accepted and
// relayed: it still feeds the followers, and prints no ERR. A late or cut
// bare C is refused, and a burst of them prints one line a second.
static void test_a_late_keepalive_is_relayed_and_a_cut_c_line_is_rate_limited()
{
    boot(ROLE_FRONT, true);
    runLoop(20);
    g_left.output.clear();
    g_right.output.clear();
    g_usb.output.clear();
    g_usb.push("V\nC KA\n");  // neither follower answers V: FRONT blocks 2 x 300 ms
    dispatchPendingCommands();
    TEST_ASSERT_TRUE_MESSAGE(contains(g_left.output, "C KA\n"), g_left.output.c_str());
    TEST_ASSERT_TRUE_MESSAGE(contains(g_right.output, "C KA\n"), g_right.output.c_str());
    TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "ERR"), g_usb.output.c_str());
    g_usb.output.clear();
    g_usb.push("V\nC WDOG\n");
    dispatchPendingCommands();
    TEST_ASSERT_TRUE(contains(g_usb.output, "WDOG FRONT on "));
    TEST_ASSERT_FALSE(contains(g_usb.output, "ERR"));

    seeFollowerSens();
    g_usb.output.clear();
    g_usb.pushTyped("CCCCC\n", 150);  // five typed bare Cs within 0.75 s
    runLoop(900);
    TEST_ASSERT_FALSE(robotCalibration.isActive());
    TEST_ASSERT_EQUAL_UINT(1, countOf(g_usb.output, "ERR C refused (line cut short)"));
    runLoop(1000);
    g_usb.pushTyped("C\n", 150);
    runLoop(400);
    TEST_ASSERT_EQUAL_UINT(2, countOf(g_usb.output, "ERR C refused (line cut short)"));
}

// Host review round 3, A3 (mutant J0f): `J<joint> 0` and a B pair with 0 clear
// that joint's T target through the sketch's own dispatch, on a leader and on
// a follower, and pass on a latched leader; another joint's target is kept.
static void test_a_zero_jog_clears_that_joints_target()
{
    struct Case
    {
        BoardRole role;
        const char *t;
        const char *zero;
        int stopped;
        int kept;
    };
    const Case cases[] = {
        {ROLE_FRONT, "T FLHL 0.5 FRHL 0.5\n", "JFLHL 0\n", 1, 4},
        {ROLE_LEFT, "T RLHL 0.5 MLHL 0.5\n", "JRLHL 0\n", 1, 4},
        {ROLE_FRONT, "T FLHL 0.5 FRHL 0.5\n", "B FRHL 0\n", 4, 1},
    };
    for (const Case &c : cases)
    {
        boot(c.role, c.role == ROLE_FRONT);
        makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
        makeReadyHall(4, 0, CAL_HIP_STROKE_EDGES);
        g_fakeHallCount[1] = -534;  // both at 0.5: live, reached targets
        g_fakeHallCount[4] = -534;
        send(c.t);
        TEST_ASSERT_TRUE_MESSAGE(g_acts[c.stopped]->hasTarget && g_acts[c.kept]->hasTarget, c.zero);
        for (int i = 0; i < 12; ++i)
        {
            runLoop(100);
            g_usb.push("C KA\n");
        }
        send(c.zero);
        for (int i = 0; i < 12; ++i)
        {
            runLoop(100);
            g_usb.push("C KA\n");
        }
        TEST_ASSERT_FALSE_MESSAGE(g_acts[c.stopped]->hasTarget, c.zero);
        TEST_ASSERT_EQUAL_INT_MESSAGE(0, g_acts[c.stopped]->currentPwm, c.zero);
        TEST_ASSERT_TRUE_MESSAGE(g_acts[c.kept]->hasTarget, c.zero);
    }

    // Latched: a zero jog passes (no refusal, no follower H prefix).
    boot(ROLE_FRONT, true);
    send("JFLKL 60\n");
    runLoop(HOST_WATCHDOG_TIMEOUT_MS + 50);
    TEST_ASSERT_TRUE(actuatorManager->isWatchdogStopped());
    g_usb.output.clear();
    g_left.output.clear();
    send("JFLKL 0\n");
    TEST_ASSERT_EQUAL_INT(0, g_acts[2]->currentPwm);
    TEST_ASSERT_FALSE(contains(g_usb.output, "refused"));
    TEST_ASSERT_EQUAL_STRING("JFLKL 0\n", g_left.output.c_str());
}

// Host review round 3, A4 (mutant C2): the C cut-short boundary is exactly
// the Stream timeout. A C dispatched 100 ms after the board's last loop work
// is refused (its read may have waited the whole timeout: a typed C whose
// stamp and read start share a millisecond); 99 ms is accepted.
static void test_the_c_cut_short_boundary_is_one_hundred_ms()
{
    for (uint32_t after : {ACTUATOR_SERIAL_LINE_TIMEOUT_MS - 1U, static_cast<uint32_t>(ACTUATOR_SERIAL_LINE_TIMEOUT_MS)})
    {
        boot(ROLE_FRONT, true);
        seeFollowerSens();
        runLoop(10);
        const uint32_t stamp = loopActivity().lastMs;
        fakeArduino::now = stamp + after;
        g_usb.output.clear();
        send("C\n");
        const bool refused = after >= ACTUATOR_SERIAL_LINE_TIMEOUT_MS;
        TEST_ASSERT_EQUAL_MESSAGE(!refused, robotCalibration.isActive(), std::to_string(after).c_str());
        TEST_ASSERT_EQUAL_MESSAGE(refused, contains(g_usb.output, "ERR C refused (line cut short)"),
                                  std::to_string(after).c_str());
        send("H\n");
    }
}

// Host review round 3, B1: a pairless cut B whose tail arrives with the next
// line in one batch is judged when that line's hook runs (not lost when it
// overwrites the line state): every joint stopped, ERR B refused; the next
// line then applies.
// Host review round 4, item 4: only a C KA or C WDOG parsed whole is exempt
// from the cut-short check. A late "C K" or "C WD" (a keep-alive or a status
// query cut short) parses as Invalid and is refused like any cut C: one
// ERR line, no usage line, nothing relayed, nothing started. Widening the
// exemption to Invalid lines fails here. The whole lines, equally late, pass.
static void test_a_late_partial_keepalive_or_status_query_is_refused()
{
    for (const char *line : {"C K\n", "C WD\n"})
    {
        boot(ROLE_FRONT, true);
        seeFollowerSens();
        runLoop(1100);  // past the previous case's one-per-second limit
        fakeArduino::now = loopActivity().lastMs + ACTUATOR_SERIAL_LINE_TIMEOUT_MS;
        g_usb.output.clear();
        g_left.output.clear();
        g_right.output.clear();
        send(line);
        TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR C refused (line cut short)"), line);
        TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "CAL ROBOT ERROR"), g_usb.output.c_str());
        TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "WDOG FRONT"), g_usb.output.c_str());
        TEST_ASSERT_FALSE_MESSAGE(contains(g_left.output, "C "), g_left.output.c_str());
        TEST_ASSERT_FALSE_MESSAGE(contains(g_right.output, "C "), g_right.output.c_str());
        TEST_ASSERT_FALSE(robotCalibration.isActive());
    }
    // The same lateness with the whole lines: accepted, relayed, no ERR.
    for (const char *line : {"C KA\n", "C WDOG\n"})
    {
        boot(ROLE_FRONT, true);
        seeFollowerSens();
        runLoop(10);
        fakeArduino::now = loopActivity().lastMs + ACTUATOR_SERIAL_LINE_TIMEOUT_MS;
        g_usb.output.clear();
        g_left.output.clear();
        send(line);
        TEST_ASSERT_FALSE_MESSAGE(contains(g_usb.output, "ERR"), g_usb.output.c_str());
        TEST_ASSERT_TRUE_MESSAGE(contains(g_left.output, line), g_left.output.c_str());
    }
}

static void test_a_pairless_cut_b_is_judged_before_the_next_line()
{
    boot(ROLE_FRONT, true);
    makeReadyHall(1, 0, CAL_HIP_STROKE_EDGES);
    send("JFLKL -100\n");
    TEST_ASSERT_EQUAL_INT(-100, g_acts[2]->currentPwm);
    g_usb.output.clear();
    g_usb.pushSplit("B FLKL", ACTUATOR_SERIAL_LINE_TIMEOUT_MS, " 0\nT FLHL 0.5\n");
    dispatchPendingCommands();
    TEST_ASSERT_EQUAL_INT(0, g_acts[2]->currentPwm);
    TEST_ASSERT_TRUE_MESSAGE(contains(g_usb.output, "ERR B refused (line cut short)"), g_usb.output.c_str());
    TEST_ASSERT_TRUE(g_acts[1]->hasTarget);  // the whole T after it applied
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
    RUN_TEST(test_typed_lines_never_move_anything);
    RUN_TEST(test_split_lines_are_refused_whole);
    RUN_TEST(test_each_command_letter_feeds_or_not);
    RUN_TEST(test_a_pairless_cut_b_line_is_refused_at_the_end_of_its_pass);
    RUN_TEST(test_a_c_before_the_first_loop_pass_is_refused);
    RUN_TEST(test_a_late_keepalive_is_relayed_and_a_cut_c_line_is_rate_limited);
    RUN_TEST(test_a_zero_jog_clears_that_joints_target);
    RUN_TEST(test_the_c_cut_short_boundary_is_one_hundred_ms);
    RUN_TEST(test_a_pairless_cut_b_is_judged_before_the_next_line);
    RUN_TEST(test_a_late_partial_keepalive_or_status_query_is_refused);
    return UNITY_END();
}
