// fw3 host-sim tests of the T law and the host watchdog (items 2, 5, 8, 9, 10):
// the real actuator_manager.h on the native fakes, driving a plant model with
// a breakaway PWM, a speed per PWM and a coast after the drive stops.

#include "unity.h"
#include "actuator_manager.h"

#include <algorithm>
#include <cmath>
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
bool g_fakeQuadrature = false;
int32_t hallHwGetEdgeCount(uint8_t slot) { return g_fakeHallCount[slot]; }
bool hallHwHasQuadrature() { return g_fakeQuadrature; }

using namespace fakeArduino;

void setUp()
{
    now = 0;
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
void tearDown() {}

namespace
{

// One joint's mechanics, in hall edges (the frame: + extends). It starts to
// move once |PWM| reaches breakawayPwm (static friction), then runs at
// edgesPerSecPerPwm x (|PWM| - holdPwm) and stops when |PWM| falls under
// holdPwm. When the drive stops it coasts on min(maxCoast, |v| x coastTau)
// edges in its last direction (the 2026-11-30 runs: 0-17 edges, the most at
// 90-120 edges/s). external: a sag or push the drive must fight.
struct JointPlant
{
    double x = 0.0;
    double v = 0.0;  // edges per second, signed
    bool moving = false;
    int breakawayPwm = 45;
    int holdPwm = 30;
    double edgesPerSecPerPwm = 1.0;
    double coastTau = 0.155;  // 17 edges at 110 edges/s
    double maxCoast = 17.0;
    double fixedCoast = -1.0;  // >= 0: every stop coasts this far (worst case)
    double coastLeft = 0.0;
    int coastSign = 0;
    bool stuck = false;
    double springBack = 0.0;     // > 0: this long after each stop it springs back
    uint32_t springDelayMs = 0;  // this far toward where it came from
    bool springPending = false;
    uint32_t springAtMs = 0;
    int starts = 0;        // breakaways (drive starts that moved)
    std::vector<uint32_t> startTimes;
    int reversals = 0;     // breakaways opposite to the one before
    int lastStartSign = 0;

    void step(int signedPwm, bool enabled, uint32_t dtMs)
    {
        const double dt = dtMs / 1000.0;
        const int magnitude = enabled ? std::abs(signedPwm) : 0;
        const int sign = signedPwm > 0 ? 1 : -1;
        if (!stuck && magnitude >= (moving ? holdPwm : breakawayPwm) && magnitude > 0)
        {
            if (!moving)
            {
                ++starts;
                startTimes.push_back(fakeArduino::now);
                if (lastStartSign != 0 && sign != lastStartSign) ++reversals;
                lastStartSign = sign;
            }
            moving = true;
            coastLeft = 0.0;
            v = sign * edgesPerSecPerPwm * (magnitude - holdPwm + 10);
            x += v * dt;
            return;
        }
        if (moving)
        {
            moving = false;
            coastSign = v > 0 ? 1 : -1;
            coastLeft = fixedCoast >= 0.0 ? fixedCoast : std::min(maxCoast, std::fabs(v) * coastTau);
            v = 0.0;
        }
        if (coastLeft > 0.0)
        {
            // Spent over about 100 ms.
            const double step = std::min(coastLeft, std::max(1.0, coastLeft) * dt / 0.1);
            x += coastSign * step;
            coastLeft -= step;
            if (coastLeft <= 0.0 && springBack > 0.0)
            {
                springPending = true;
                springAtMs = fakeArduino::now + springDelayMs;
            }
        }
        else if (springPending && static_cast<int32_t>(fakeArduino::now - springAtMs) >= 0)
        {
            springPending = false;
            x -= coastSign * springBack;
        }
    }
};

// One Hall actuator on pins 0-4 (slot 0) homed at count 0 with [lo, hi].
LinearActuator makeHall(int lo, int hi, const char *name = "FLHL")
{
    g_fakeHallCount[0] = 0;  // home at count 0
    LinearActuator actuator(name, 0, 1, 2, 3, 4, 0);
    actuator.init();
    actuator.setControlConfig(LinearActuator::ControlConfig(5, 10, 20, 10, 2.0f));  // the sketch's ACTUATOR_CONFIG
    actuator.setSensor(JointSensor::Hall);
    actuator.setHome();
    actuator.minStop = lo;
    actuator.maxStop = hi;
    actuator.encFlags |= ACTUATOR_FLAG_LIMITS_VALID;
    return actuator;
}

int drivenPwm() { return digital[2] ? pwm[0] - pwm[1] : 0; }

// Runs the actuator against the plant for ms, one update per loopMs.
struct Run
{
    LinearActuator &actuator;
    JointPlant &plant;
    uint32_t loopMs;
    std::vector<std::pair<uint32_t, int>> pwmTrace;  // (t since start, PWM)
    uint32_t startMs;

    Run(LinearActuator &a, JointPlant &p, uint32_t loop) : actuator(a), plant(p), loopMs(loop), startMs(now) {}

    void until(uint32_t ms, bool (*stop)(const LinearActuator &) = nullptr)
    {
        for (uint32_t elapsed = 0; elapsed < ms; elapsed += loopMs)
        {
            now += loopMs;
            plant.step(drivenPwm(), digital[2] != 0, loopMs);
            g_fakeHallCount[0] = -static_cast<int32_t>(std::lround(plant.x));
            actuator.update();
            pwmTrace.push_back(std::make_pair(now - startMs, actuator.currentPwm));
            if (stop != nullptr && stop(actuator)) return;
        }
    }
};

bool stoppedTarget(const LinearActuator &a) { return !a.hasTarget; }

double targetFraction(int edges, int range) { return (edges + 0.5) / range; }

}  // namespace

// Item 8, the stuck joint: the guard trips ERR STALL the same time after T
// whatever the loop pass (10 ms like LEFT/RIGHT, 50 ms like FRONT under load),
// and the time-paced ramp has it at full PWM long before (hallcal-1125 at 50 ms
// loops ramped 5 per pass: PWM 20 at 0.2 s, 60 at 0.6 s, 105 at 1.05 s).
static void test_stuck_joint_trips_err_stall_on_time_at_any_loop_rate()
{
    for (uint32_t loopMs : {10U, 30U, 50U})
    {
        now = 1000;
        LinearActuator actuator = makeHall(0, 1069);
        JointPlant plant;
        plant.stuck = true;
        TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(600, 1069)));
        Run run(actuator, plant, loopMs);
        run.until(3000, stoppedTarget);
        const uint32_t tripMs = now - run.startMs;
        const std::string label = "loop " + std::to_string(loopMs) + " ms: trip at " + std::to_string(tripMs);
        TEST_ASSERT_FALSE_MESSAGE(actuator.hasTarget, label.c_str());
        TEST_ASSERT_TRUE_MESSAGE(actuator.encFlags & ACTUATOR_FLAG_ERR_STALL, label.c_str());
        // The guard's clock starts when the PWM reaches the floor (20, 30-40 ms
        // into the ramp); the window is 1000 ms, checked once per pass.
        TEST_ASSERT_TRUE_MESSAGE(tripMs >= 1000 && tripMs <= 1040 + loopMs, label.c_str());
        // PWM over time: 50 by 0.1 s, the cap (150) by 0.3 s + one pass.
        int at100 = 0;
        int at350 = 0;
        for (const auto &sample : run.pwmTrace)
        {
            if (sample.first <= 100 + loopMs / 2) at100 = sample.second;
            if (sample.first <= 300 + loopMs) at350 = sample.second;
        }
        TEST_ASSERT_TRUE_MESSAGE(at100 >= 40, label.c_str());
        TEST_ASSERT_EQUAL_INT_MESSAGE(ACTUATOR_ENC_MAX_PWM, at350, label.c_str());
    }
}

// Item 8, the loaded breakaway: a joint that needs PWM 110-130 to break free
// (run 7's loaded joints), sent a lead of 150, reaches it in 0.22-0.26 s at
// any loop rate and moves on: no ERR STALL. On hallcal-1125's per-pass ramp at FRONT's 50 ms loop
// PWM 110 came only 1.1 s after T, past the 1.04 s stall trip.
static void test_loaded_breakaway_does_not_trip_err_stall()
{
    for (int breakaway : {110, 130})
        for (uint32_t loopMs : {10U, 50U})
        {
            now = 5000;
            LinearActuator actuator = makeHall(0, 1069);
            JointPlant plant;
            plant.x = 400;
            plant.breakawayPwm = breakaway;
            plant.holdPwm = 60;
            g_fakeHallCount[0] = -400;
            TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(550, 1069)));  // a 150-edge lead
            Run run(actuator, plant, loopMs);
            run.until(4000);
            const std::string label = "breakaway " + std::to_string(breakaway) + " loop " + std::to_string(loopMs);
            uint32_t breakawayMs = 0;
            for (const auto &sample : run.pwmTrace)
                if (breakawayMs == 0 && sample.second >= breakaway) breakawayMs = sample.first;
            // 5 PWM per 10 ms: PWM 110 at 0.22 s, 130 at 0.26 s (+ one pass).
            TEST_ASSERT_TRUE_MESSAGE(breakawayMs > 0 && breakawayMs <= static_cast<uint32_t>(breakaway * 2 + loopMs),
                                     (label + " at " + std::to_string(breakawayMs)).c_str());
            TEST_ASSERT_EQUAL_UINT8_MESSAGE(0, actuator.encFlags & ACTUATOR_FLAG_ERR_STALL, label.c_str());
            TEST_ASSERT_TRUE_MESSAGE(actuator.isPositionReadable(), label.c_str());
            // It broke free and ran to within the small-error zone; the rest
            // (under 60 edges, PWM 59 cannot move it) ends in the quiet stop.
            TEST_ASSERT_TRUE_MESSAGE(plant.starts >= 1, label.c_str());
            TEST_ASSERT_TRUE_MESSAGE(plant.x >= 550 - ACTUATOR_ENC_SMALL_ERROR_EDGES && plant.x <= 550,
                                     (label + " x " + std::to_string(plant.x)).c_str());
        }
}

// Item 8: the ramp's catch-up is capped. A new T after idle starts its ramp
// clock afresh (no jump), and one pass after a long block adds at most
// ACTUATOR_RAMP_MAX_CATCHUP_STEPS steps.
static void test_ramp_catch_up_is_capped()
{
    now = 100;
    LinearActuator actuator = makeHall(0, 1069);
    now = 60000;  // a long idle since the last ramp step
    TEST_ASSERT_TRUE(actuator.setTarget(0.9f));
    actuator.update();
    TEST_ASSERT_EQUAL_INT(0, actuator.currentPwm);
    now += 50;  // one 50 ms pass: 5 steps
    actuator.update();
    TEST_ASSERT_EQUAL_INT(25, actuator.currentPwm);
    now += 500;  // a 0.5 s block: capped at 6 steps
    actuator.update();
    TEST_ASSERT_EQUAL_INT(25 + 5 * static_cast<int>(ACTUATOR_RAMP_MAX_CATCHUP_STEPS), actuator.currentPwm);
}

// Item 9, the large-error law is hallcal-1125's: for errors at the hosts'
// leads (70-130) the steady PWM is the error (Kp 1.0).
static void test_large_errors_keep_pwm_equal_to_the_error()
{
    for (int lead : {60, 70, 100, 130, 150, 200})
    {
        now = 0;
        LinearActuator actuator = makeHall(0, 1069);
        g_fakeHallCount[0] = -300;
        TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(300 + lead, 1069)));
        for (int i = 0; i < 60; ++i)
        {
            now += 10;
            actuator.update();
        }
        TEST_ASSERT_EQUAL_INT_MESSAGE(std::min(lead, ACTUATOR_ENC_MAX_PWM), actuator.currentPwm,
                                      std::to_string(lead).c_str());
    }
}

// Item 9: small errors are corrected. hallcal-1125 left any error under about
// 20 (PWM = error under the drive floor): run 8 kept six joints 7-12 off.
// Now a joint that breaks free under PWM 59 (the unloaded joints of
// 2026-11-30: 40-100) is brought within the hold band, with at most one
// reversal, from every error 8-59.
static void test_small_errors_are_corrected_without_hunting()
{
    for (int breakaway : {40, 50, 59})
        for (int error = ACTUATOR_ENC_ERR_DEADBAND_EDGES; error < ACTUATOR_ENC_SMALL_ERROR_EDGES; error += 3)
            for (int sign : {1, -1})
            {
                now = 0;
                LinearActuator actuator = makeHall(0, 1069);
                JointPlant plant;
                plant.x = 500;
                plant.breakawayPwm = breakaway;
                plant.holdPwm = breakaway - 15;
                g_fakeHallCount[0] = -500;
                TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(500 + sign * error, 1069)));
                const int target = actuator.currentTarget;
                Run run(actuator, plant, 10);
                run.until(5000);
                const std::string label = "breakaway " + std::to_string(breakaway) + " error " +
                    std::to_string(sign * error) + ": x " + std::to_string(plant.x);
                TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - target) < ACTUATOR_ENC_ERR_DEADBAND_EDGES, label.c_str());
                TEST_ASSERT_TRUE_MESSAGE(plant.reversals <= 1, label.c_str());
                TEST_ASSERT_EQUAL_INT_MESSAGE(0, actuator.currentPwm, label.c_str());
                TEST_ASSERT_EQUAL_UINT8_MESSAGE(0, actuator.encFlags & ACTUATOR_FLAG_ERR_STALL, label.c_str());
            }
}

// Item 9, no limit cycle: even a plant that coasts the runs' worst 17 edges
// after every stop (a stop band of 4 and a hold band of 8 could not absorb
// that) settles: after one reversal the joint holds instead of chasing the
// coast, and its drive stays off. With the runs' speed-dependent coast (17 at
// 110 edges/s) it settles inside the hold band.
static void test_no_limit_cycle_with_the_runs_worst_coast()
{
    for (double fixedCoast : {-1.0, 9.0, 17.0})
        for (int error : {8, 20, 45, 59, 120, 300})
        {
            now = 0;
            LinearActuator actuator = makeHall(0, 1069);
            JointPlant plant;
            plant.x = 400;
            plant.breakawayPwm = 45;
            plant.holdPwm = 30;
            plant.fixedCoast = fixedCoast;
            g_fakeHallCount[0] = -400;
            TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400 + error, 1069)));
            Run run(actuator, plant, 10);
            run.until(10000);
            const std::string label = "coast " + std::to_string(fixedCoast) + " error " + std::to_string(error) +
                ": starts " + std::to_string(plant.starts) + " x " + std::to_string(plant.x);
            TEST_ASSERT_TRUE_MESSAGE(plant.reversals <= ACTUATOR_ENC_MAX_REVERSALS + 1, label.c_str());
            TEST_ASSERT_TRUE_MESSAGE(plant.starts <= 3, label.c_str());
            // Quiet for the last 5 s: no limit cycle.
            for (const auto &sample : run.pwmTrace)
                if (sample.first > 5000) TEST_ASSERT_EQUAL_INT_MESSAGE(0, sample.second, label.c_str());
            if (fixedCoast < 0.0)
                TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - actuator.currentTarget) < ACTUATOR_ENC_ERR_DEADBAND_EDGES,
                                         label.c_str());
            else
                TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - actuator.currentTarget) <= fixedCoast, label.c_str());
        }
}

// Item 9 and PLAN.md C6: a held, loaded joint (it needs PWM 100 to move) that
// sags up to 33 counts tries a small correction under PWM 60, cannot move,
// and ends in the 3 s quiet stop: target cleared, home kept, no ERR STALL.
// The same is what a small loaded correction does (run 8's 7-12 count
// offsets under load): a quiet stop, nothing forced.
static void test_loaded_sag_ends_in_the_quiet_stop_with_its_home_kept()
{
    for (int sag : {9, 12, 20, 33})
    {
        now = 0;
        LinearActuator actuator = makeHall(0, 1069);
        JointPlant plant;
        plant.x = 600;
        plant.breakawayPwm = 100;
        plant.holdPwm = 60;
        g_fakeHallCount[0] = -600;
        TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(600, 1069)));
        Run run(actuator, plant, 10);
        run.until(500);
        TEST_ASSERT_TRUE(actuator.hasTarget);
        plant.x -= sag;  // the load back-drives it
        run.until(5000, stoppedTarget);
        const std::string label = "sag " + std::to_string(sag);
        TEST_ASSERT_FALSE_MESSAGE(actuator.hasTarget, label.c_str());
        TEST_ASSERT_EQUAL_UINT8_MESSAGE(0, actuator.encFlags & ACTUATOR_FLAG_ERR_STALL, label.c_str());
        TEST_ASSERT_TRUE_MESSAGE(actuator.encFlags & ACTUATOR_FLAG_HOMED, label.c_str());
        TEST_ASSERT_EQUAL_CHAR_MESSAGE('E', actuator.sensorStateCode(), label.c_str());
        int peak = 0;
        for (const auto &sample : run.pwmTrace) peak = std::max(peak, std::abs(sample.second));
        TEST_ASSERT_TRUE_MESSAGE(peak <= ACTUATOR_ENC_SMALL_MAX_PWM, label.c_str());
        TEST_ASSERT_TRUE_MESSAGE(actuator.stallLatchQuiet, label.c_str());
    }
}

// Item 9: a T at the current position stops a moving joint at once (the stop
// band cuts the drive, no ramp down), so the host's stop leaves only the
// mechanical coast.
static void test_a_stop_target_cuts_the_drive_at_once()
{
    LinearActuator actuator = makeHall(0, 1069);
    g_fakeHallCount[0] = -300;
    TEST_ASSERT_TRUE(actuator.setTarget(0.9f));
    for (int i = 0; i < 40; ++i)
    {
        now += 10;
        actuator.update();
    }
    TEST_ASSERT_EQUAL_INT(ACTUATOR_ENC_MAX_PWM, actuator.currentPwm);
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(300, 1069)));
    now += 10;
    actuator.update();
    TEST_ASSERT_EQUAL_INT(0, actuator.currentPwm);
    TEST_ASSERT_EQUAL_INT(LOW, digital[2]);
}

namespace
{

// A board of six joints (yaw, hip, knee per leg) on pins 5j..5j+4.
struct Board
{
    const char *names[6] = {"FLHY", "FLHL", "FLKL", "FRHY", "FRHL", "FRKL"};
    LinearActuator *acts[6];
    ActuatorManager manager;
    Print output;
    Print leftOut;   // what a leader writes to its follower links
    Print rightOut;
    PrintCalibrationSink leftSink{&leftOut};
    PrintCalibrationSink rightSink{&rightOut};

    Board() : acts{}, manager(makeActs(), 6) {}

    // A leader with both follower links (the T/B/J/H hook hands them over).
    void link() { manager.setFollowerLinks(&leftSink, &rightSink); }

    LinearActuator **makeActs()
    {
        for (int j = 0; j < 6; ++j)
            acts[j] = new LinearActuator(names[j], 5 * j, 5 * j + 1, 5 * j + 2, 5 * j + 3, 5 * j + 4,
                                         static_cast<int8_t>(j));
        return acts;
    }

    ~Board()
    {
        for (LinearActuator *a : acts) delete a;
    }

    void boot(BoardRole role = ROLE_FRONT)
    {
        manager.setCalibrationOutput(&output, role);
        manager.initAll();
        for (LinearActuator *a : acts)
            a->setControlConfig(LinearActuator::ControlConfig(5, 10, 20, 10, 2.0f));
        // Hips [0, 1069] and knees [-777, 0], homed at count 0.
        for (int j = 0; j < 6; ++j)
        {
            if (j % 3 == 0) continue;
            acts[j]->setSensor(JointSensor::Hall);
            acts[j]->setHome();
            acts[j]->minStop = j % 3 == 1 ? 0 : -777;
            acts[j]->maxStop = j % 3 == 1 ? CAL_HIP_STROKE_EDGES : 0;
            acts[j]->encFlags |= ACTUATOR_FLAG_LIMITS_VALID;
        }
        output.output.clear();
    }

    void loop(uint32_t ms, uint32_t loopMs = 10)
    {
        for (uint32_t elapsed = 0; elapsed < ms; elapsed += loopMs)
        {
            now += loopMs;
            manager.updateAll();
        }
    }

    void applyT(const char *name, float value)
    {
        Command command{name, value};
        manager.noteHostCommand('T');
        manager.applyCommands(&command, 1);
    }

    bool anyDriven() const
    {
        for (int j = 0; j < 6; ++j)
            if (digital[5 * j + 2] != 0) return true;
        return false;
    }
};

size_t countOf(const std::string &text, const char *needle)
{
    size_t found = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + 1)) ++found;
    return found;
}

}  // namespace

// Item 2: a board armed by a T target and fed no line trips 750 ms after the
// last line: motors off, targets cleared, homes kept, one ERR WDOG line. It
// stays latched (T and nonzero jogs refused with a line, a jog of 0 allowed)
// until an H re-arms it.
static void test_watchdog_trips_latches_and_rearms_on_h()
{
    Board board;
    now = 10000;
    board.boot();
    board.applyT("FLHL", 0.5f);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    const uint32_t lastLine = now;
    board.loop(HOST_WATCHDOG_TIMEOUT_MS - 20);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
    board.loop(40);
    TEST_ASSERT_TRUE(board.manager.isWatchdogStopped());
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_FALSE(board.anyDriven());
    TEST_ASSERT_TRUE(board.acts[1]->encFlags & ACTUATOR_FLAG_HOMED);
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR WDOG FRONT no host command for "));
    TEST_ASSERT_TRUE(board.output.output.find(" ms: motors off, homes kept; send H to re-arm\n") != std::string::npos);
    TEST_ASSERT_TRUE(board.manager.hostWatchdog().lastSilenceMs() >= HOST_WATCHDOG_TIMEOUT_MS);
    TEST_ASSERT_TRUE(board.manager.hostWatchdog().lastSilenceMs() <= HOST_WATCHDOG_TIMEOUT_MS + 10);
    (void)lastLine;

    // Latched: T and jogs refused (and the board stays quiet: no second trip).
    board.output.output.clear();
    board.applyT("FLHL", 0.6f);
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_TRUE(board.output.output.find("ERR WDOG FRONT stopped: T refused, send H\n") != std::string::npos);
    board.manager.noteHostCommand('J');
    board.manager.handleJog("FLKL", 100);
    TEST_ASSERT_EQUAL_INT(0, board.acts[2]->currentPwm);
    board.loop(1100);
    board.manager.noteHostCommand('J');
    board.manager.handleJog("FLKL", -80);
    TEST_ASSERT_EQUAL_INT(0, board.acts[2]->currentPwm);
    TEST_ASSERT_TRUE(board.output.output.find("ERR WDOG FRONT stopped: jog refused, send H\n") != std::string::npos);
    board.manager.handleJog("FLKL", 0);  // a stop is always fine
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR WDOG FRONT stopped: T refused"));
    board.loop(3000);
    TEST_ASSERT_EQUAL_UINT(0, countOf(board.output.output, "no host command"));

    // H re-arms: T drives again.
    board.manager.noteHostCommand('H');
    board.manager.holdAll();
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
    board.applyT("FLHL", 0.6f);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
}

// Item 2: a board with nothing live never trips, however long the silence;
// one fed at the keep-alive period never trips while a target is live.
static void test_watchdog_needs_a_live_joint_and_respects_the_keepalive()
{
    Board board;
    board.boot();
    board.loop(10000);
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
    TEST_ASSERT_EQUAL_UINT(0, countOf(board.output.output, "ERR WDOG"));

    g_fakeHallCount[1] = -320;  // FLHL at 320: a T there stays live without moving
    board.applyT("FLHL", 0.3f);
    TEST_ASSERT_EQUAL_INT(320, board.acts[1]->currentTarget);
    for (int i = 0; i < 100; ++i)
    {
        board.loop(HOST_WATCHDOG_KEEPALIVE_PERIOD_MS);
        board.manager.noteHostCommand('C');  // C KA
    }
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    // A gap just under the timeout (the laptop's 0.41 s batch gap and more).
    board.loop(HOST_WATCHDOG_TIMEOUT_MS - 10);
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
    board.manager.noteHostCommand('C');
    board.loop(HOST_WATCHDOG_TIMEOUT_MS - 10);
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());

    // A nonzero jog arms it too.
    board.manager.noteHostCommand('H');
    board.manager.holdAll();
    board.manager.noteHostCommand('J');
    board.manager.handleJog("FRHL", -90);
    board.loop(HOST_WATCHDOG_TIMEOUT_MS + 20);
    TEST_ASSERT_TRUE(board.manager.isWatchdogStopped());
    TEST_ASSERT_EQUAL_INT(0, board.acts[4]->currentPwm);
}

// Item 2: the WDOG status line (the reply to C WDOG and the boot line).
static void test_watchdog_status_line()
{
    Board board;
    board.boot(ROLE_LEFT);
    PrintCalibrationSink sink(&board.output);
    board.manager.printWatchdogStatus(sink);
    TEST_ASSERT_EQUAL_STRING("WDOG LEFT on timeout_ms=750 state=idle cal=on fw=dev-local pins=REV3\n",
                             board.output.output.c_str());
    board.output.output.clear();
    board.manager.noteHostCommand('T');
    Command command{"RLHL", 0.5f};
    board.acts[1]->name = "RLHL";
    board.manager.applyCommands(&command, 1);
    board.manager.printWatchdogStatus(sink);
    TEST_ASSERT_EQUAL_STRING("WDOG LEFT on timeout_ms=750 state=armed cal=on fw=dev-local pins=REV3\n",
                             board.output.output.c_str());
    board.loop(HOST_WATCHDOG_TIMEOUT_MS + 20);
    board.output.output.clear();
    board.manager.printWatchdogStatus(sink);
    TEST_ASSERT_EQUAL_STRING("WDOG LEFT on timeout_ms=750 state=stopped cal=on fw=dev-local pins=REV3\n",
                             board.output.output.c_str());
    TEST_ASSERT_EQUAL_STRING("dev-local-REV3", KRABBY_FW_COMMIT);
}

// Item 2, the readStringUntil fix: a T line whose read took the whole Stream
// timeout may be cut short ("0.48" read as "0.4"): it is refused whole, and
// its joints stopped. A line read in time is applied.
static void test_cut_short_t_line_is_refused()
{
    Board board;
    board.boot();
    board.manager.noteHostCommand('T');
    now += ACTUATOR_SERIAL_LINE_TIMEOUT_MS - 1;
    Command command{"FLHL", 0.4f};
    board.manager.applyCommands(&command, 1);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    board.manager.noteHostCommand('T');
    now += ACTUATOR_SERIAL_LINE_TIMEOUT_MS;
    board.manager.applyCommands(&command, 1);
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_TRUE(board.output.output.find("ERR T refused (line cut short): send each line in one write\n") !=
                     std::string::npos);
    // applyCommands without a T line before it (the host sim's API) is never cut short.
    now += 5000;
    board.manager.applyCommands(&command, 1);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
}

// X1: hip T is refused past ACTUATOR_STAND_HIP_T_MAX_EDGES (760); pose A (hip
// 591 with knee T live) and the first-stand PLAN's hips to 755 pass; a knee is
// not limited by it.
static void test_x1_hip_limit_refuses_past_760_and_passes_pose_a_and_the_plan()
{
    Board board;
    board.boot();
    for (int hip : {8, 534, 560, 591, 620, 755, 760})
    {
        board.applyT("FLHL", targetFraction(hip, CAL_HIP_STROKE_EDGES));
        TEST_ASSERT_TRUE_MESSAGE(board.acts[1]->hasTarget, std::to_string(hip).c_str());
        TEST_ASSERT_EQUAL_INT(hip, board.acts[1]->currentTarget);
    }
    board.applyT("FLKL", 1.0f - 326.0f / 777.0f);  // pose A's knee, 451 from its switch
    TEST_ASSERT_TRUE(board.acts[2]->hasTarget);
    board.output.output.clear();
    board.applyT("FLHL", targetFraction(761, CAL_HIP_STROKE_EDGES));
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_STRING("ERR T refused FLHL (hip limit 760)\n", board.output.output.c_str());
    board.applyT("FRHL", 0.9f);
    TEST_ASSERT_FALSE(board.acts[4]->hasTarget);
    board.applyT("FLKL", 0.1f);  // a knee far out: not X1's business
    TEST_ASSERT_TRUE(board.acts[2]->hasTarget);
}

// Nothing clamps silently: a T outside [0, 1] or moved by a Hall inset goes
// to the clamped target and prints (rate-limited) "WARN T clamped ...".
static void test_clamped_targets_are_reported()
{
    Board board;
    board.boot();
    board.applyT("FLKL", 1.0f);  // the knee's curl end: inset 25 short of 0
    TEST_ASSERT_TRUE(board.acts[2]->hasTarget);
    TEST_ASSERT_EQUAL_INT(-ACTUATOR_ENC_STOP_INSET_EDGES, board.acts[2]->currentTarget);
    TEST_ASSERT_EQUAL_STRING("WARN T clamped FLKL (to its limits)\n", board.output.output.c_str());
    board.applyT("FLHL", -0.2f);
    TEST_ASSERT_EQUAL_INT(ACTUATOR_ENC_SWITCH_INSET_EDGES, board.acts[1]->currentTarget);
    TEST_ASSERT_EQUAL_UINT(2, countOf(board.output.output, "WARN T clamped"));  // another joint: printed
    board.applyT("FLHL", -0.2f);
    TEST_ASSERT_EQUAL_UINT(2, countOf(board.output.output, "WARN T clamped"));  // the same: rate-limited
    now += ACTUATOR_T_REFUSED_LOG_INTERVAL_MS;
    board.applyT("FLHL", -0.2f);
    TEST_ASSERT_EQUAL_UINT(3, countOf(board.output.output, "WARN T clamped"));
    board.output.output.clear();
    board.applyT("FLHL", 0.5f);  // inside: no line
    TEST_ASSERT_TRUE(board.output.output.empty());
}

// Item 10: a follower keeps its status lines out of the loop pass that
// carries its telemetry line: only 15-35 ms after it, or once its telemetry
// has been quiet for 120 ms. The leader is never held.
static void test_follower_output_window()
{
    Board follower;
    follower.boot(ROLE_LEFT);
    TEST_ASSERT_TRUE(follower.manager.mayPrintStatusLines());  // no telemetry yet
    Print telemetry;
    now = 20000;
    follower.manager.printTelemetry(telemetry);
    const uint32_t t0 = now;
    for (uint32_t dt = 0; dt <= 50; dt += 5)
    {
        now = t0 + dt;
        const bool expected = dt >= CAL_FOLLOWER_LINE_WINDOW_START_MS && dt <= CAL_FOLLOWER_LINE_WINDOW_END_MS;
        TEST_ASSERT_EQUAL_MESSAGE(expected, follower.manager.mayPrintStatusLines(), std::to_string(dt).c_str());
    }
    now = t0 + CAL_FOLLOWER_LINE_STALE_TELEMETRY_MS + 1;
    TEST_ASSERT_TRUE(follower.manager.mayPrintStatusLines());

    Board leader;
    leader.boot(ROLE_FRONT);
    leader.manager.printTelemetry(telemetry);
    TEST_ASSERT_TRUE(leader.manager.mayPrintStatusLines());

    // The SENS line waits for the window on a follower.
    hallHwHasQuadrature();
    follower.output.output.clear();
    now = t0 + 1000;
    follower.manager.printTelemetry(telemetry);
    follower.acts[1]->clearHome();  // a state change: a SENS line is due
    now += 2;
    follower.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(0, countOf(follower.output.output, "SENS LEFT"));
    now += 20;
    follower.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(1, countOf(follower.output.output, "SENS LEFT"));
}

// Review F-8b: a reversal into a small correction goes through a stop: the
// pass that sees the error change side cuts the drive, the next starts the
// other way at PWM 30 (hallcal-1125 ramped through zero; fw3 before this fix
// jumped from +150 to -30 in one pass).
static void test_a_reversal_goes_through_a_stop()
{
    LinearActuator actuator = makeHall(0, 1069);
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(300, 1069)));
    for (int i = 0; i < 40; ++i)
    {
        now += 10;
        actuator.update();
    }
    TEST_ASSERT_EQUAL_INT(ACTUATOR_ENC_MAX_PWM, actuator.currentPwm);
    g_fakeHallCount[0] = -312;  // a long pass: 12 past the target
    now += 80;
    actuator.update();
    TEST_ASSERT_EQUAL_INT(0, actuator.currentPwm);
    TEST_ASSERT_EQUAL_INT(LOW, digital[2]);
    now += 10;
    actuator.update();
    TEST_ASSERT_EQUAL_INT(-ACTUATOR_ENC_SMALL_START_PWM, actuator.currentPwm);
}

// Review F-4: after its one reversal a joint holds rather than chase its own
// coast, but once it has rested, a push off its rest position (a sag under
// load, a bump) is corrected again whichever side it is on: no one-sided
// dead zone of up to 59 edges.
static void test_a_push_after_rest_is_corrected_after_a_reversal()
{
    for (double fixedCoast : {17.0, -1.0})
        for (int push : {20, 40})
        {
            now = 0;
            LinearActuator actuator = makeHall(0, 1069);
            JointPlant plant;
            plant.x = 400;
            plant.fixedCoast = fixedCoast;
            g_fakeHallCount[0] = -400;
            TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(520, 1069)));
            const int target = actuator.currentTarget;
            Run run(actuator, plant, 10);
            run.until(4000);
            const std::string label = "coast " + std::to_string(fixedCoast) + " push " + std::to_string(push);
            TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - target) <= 17.0, label.c_str());
            // Push it away from the target on the side it came to rest.
            const double side = plant.x < target ? -1.0 : (plant.x > target ? 1.0 : -1.0);
            plant.x += side * push;
            const int startsBefore = plant.starts;
            run.pwmTrace.clear();
            run.startMs = now;
            run.until(6000);
            TEST_ASSERT_TRUE_MESSAGE(plant.starts > startsBefore, (label + ": never corrected").c_str());
            TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - target) <= 17.0,
                                     (label + " x " + std::to_string(plant.x)).c_str());
            TEST_ASSERT_TRUE_MESSAGE(plant.starts - startsBefore <= 2, label.c_str());
            for (const auto &sample : run.pwmTrace)
                if (sample.first > 4000) TEST_ASSERT_EQUAL_INT_MESSAGE(0, sample.second, label.c_str());
        }
}

// Review F-1: a latched leader refuses a T or a nonzero jog whole (for any
// joint name: a follower's too) and writes a bare H to both follower links
// first, so the line the frozen sketch then forwards is the rest of an H
// line there. Its own trip sends both followers an H line.
static void test_a_latched_leader_holds_its_followers()
{
    Board board;
    now = 10000;
    board.boot();
    board.link();
    board.applyT("FLHL", 0.5f);
    board.loop(HOST_WATCHDOG_TIMEOUT_MS + 20);
    TEST_ASSERT_TRUE(board.manager.isWatchdogStopped());
    TEST_ASSERT_EQUAL_STRING("H\n", board.leftOut.output.c_str());
    TEST_ASSERT_EQUAL_STRING("H\n", board.rightOut.output.c_str());
    board.leftOut.output.clear();
    board.rightOut.output.clear();

    board.applyT("FLHL", 0.6f);
    TEST_ASSERT_EQUAL_STRING("H", board.leftOut.output.c_str());
    TEST_ASSERT_EQUAL_STRING("H", board.rightOut.output.c_str());
    board.leftOut.output.clear();
    board.rightOut.output.clear();
    board.output.output.clear();
    board.manager.noteHostCommand('J');
    board.manager.handleJog("RLHL", 100);  // a follower's joint
    TEST_ASSERT_EQUAL_STRING("H", board.leftOut.output.c_str());
    TEST_ASSERT_EQUAL_STRING("ERR WDOG FRONT stopped: jog refused, send H\n", board.output.output.c_str());
    board.leftOut.output.clear();
    board.manager.handleJog("RLHL", 0);  // a stop is passed on as it is
    TEST_ASSERT_EQUAL_STRING("", board.leftOut.output.c_str());

    board.manager.noteHostCommand('H');
    board.manager.holdAll();
    board.applyT("FLHL", 0.6f);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_STRING("", board.leftOut.output.c_str());
}

// Review F-1: a follower's trip, relayed to the leader (abortCalibration('W')
// through the robot calibration hook), stops the leader too: motors off,
// latched, one line, an H line to both followers.
static void test_a_follower_trip_stops_the_leader()
{
    Board board;
    board.boot();
    board.link();
    board.applyT("FLHL", 0.5f);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    board.output.output.clear();
    board.manager.abortCalibration(HOST_WATCHDOG_ABORT_CAUSE);
    TEST_ASSERT_TRUE(board.manager.isWatchdogStopped());
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_FALSE(board.anyDriven());
    TEST_ASSERT_EQUAL_STRING(
        "ERR WDOG FRONT stopped: follower watchdog, motors off, homes kept; send H to re-arm\n",
        board.output.output.c_str());
    TEST_ASSERT_EQUAL_STRING("H\n", board.leftOut.output.c_str());
    TEST_ASSERT_EQUAL_STRING("H\n", board.rightOut.output.c_str());
    board.manager.abortCalibration(HOST_WATCHDOG_ABORT_CAUSE);  // the follower's next line
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR WDOG FRONT stopped: follower watchdog"));
    board.manager.noteHostCommand('H');
    board.manager.holdAll();
    TEST_ASSERT_FALSE(board.manager.isWatchdogStopped());
}

// Review F-3: one line per reason per second only while it is about the same
// joints; a refusal or clamp of another joint prints at once.
static void test_each_refused_joint_gets_its_line()
{
    Board board;
    board.boot();
    board.applyT("FLHL", 0.9f);
    TEST_ASSERT_EQUAL_STRING("ERR T refused FLHL (hip limit 760)\n", board.output.output.c_str());
    now += 300;
    board.applyT("FRHL", 0.9f);
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR T refused FRHL (hip limit 760)\n"));
    now += 300;
    board.applyT("FRHL", 0.9f);  // the same again: quiet
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR T refused FRHL"));
    board.output.output.clear();
    board.applyT("FLKL", 2.0f);
    now += 350;
    board.applyT("FRKL", 2.0f);
    TEST_ASSERT_EQUAL_STRING("WARN T clamped FLKL (to its limits)\nWARN T clamped FRKL (to its limits)\n",
                             board.output.output.c_str());
}

// Review N-3: the rest rule gives the reversal budget back at most
// ACTUATOR_ENC_MAX_REST_RESTORES times per target. A plant that springs back
// 5 edges 700 ms after every stop, with the runs' worst 17-edge coast, used to
// hunt for ever (32 starts in 40 s); now it settles.
static void test_a_spring_back_plant_cannot_hunt()
{
    for (int error : {20, 45, 120})
    {
        now = 0;
        LinearActuator actuator = makeHall(0, 1069);
        JointPlant plant;
        plant.x = 400;
        plant.fixedCoast = 17.0;
        plant.springBack = 5.0;
        plant.springDelayMs = 700;
        g_fakeHallCount[0] = -400;
        TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400 + error, 1069)));
        Run run(actuator, plant, 10);
        run.until(40000);
        const std::string label = "error " + std::to_string(error) + ": starts " + std::to_string(plant.starts);
        TEST_ASSERT_TRUE_MESSAGE(plant.starts <= 2 + 2 * ACTUATOR_ENC_MAX_REST_RESTORES, label.c_str());
        for (const auto &sample : run.pwmTrace)
            if (sample.first > 20000) TEST_ASSERT_EQUAL_INT_MESSAGE(0, sample.second, label.c_str());
    }
}

// Review N-1: joints refused in turn print one line each per interval, not
// one per command.
static void test_alternating_refusals_print_once_per_joint()
{
    Board board;
    board.boot();
    for (int i = 0; i < 10; ++i)
    {
        board.applyT(i % 2 ? "FRHL" : "FLHL", 0.9f);
        now += 50;
    }
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR T refused FLHL"));
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "ERR T refused FRHL"));
    now += ACTUATOR_T_REFUSED_LOG_INTERVAL_MS;
    board.applyT("FRHL", 0.9f);
    TEST_ASSERT_EQUAL_UINT(2, countOf(board.output.output, "ERR T refused FRHL"));
}

// Host review round 2, A2: a joint that relaxes 5-8 edges back toward its
// load right after each stop restarted on the same side for ever (each start
// made progress, so no stall window ended it: a 2-3 Hz buzz). Now a target
// gets at most ACTUATOR_ENC_MAX_CORRECTIONS correction starts, then it holds
// (drive off, target kept) until the target moves.
static void test_a_relaxing_joint_stops_restarting()
{
    for (double relax : {5.0, 8.0})
        for (int error : {20, 45, 120})
        {
            now = 0;
            LinearActuator actuator = makeHall(0, 1069);
            JointPlant plant;
            plant.x = 400;
            plant.fixedCoast = 2.0;
            plant.springBack = relax;
            plant.springDelayMs = 50;
            g_fakeHallCount[0] = -400;
            TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400 + error, 1069)));
            Run run(actuator, plant, 10);
            run.until(20000);
            const std::string label = "relax " + std::to_string(relax) + " error " + std::to_string(error) +
                ": starts " + std::to_string(plant.starts);
            // After its budget, at most one short drive per refill (no 2-3 Hz buzz).
            TEST_ASSERT_TRUE_MESSAGE(plant.starts <= ACTUATOR_ENC_MAX_CORRECTIONS + 1 +
                                                         20000 / ACTUATOR_ENC_CORRECTION_REFILL_MS,
                                     label.c_str());
            for (size_t i = ACTUATOR_ENC_MAX_CORRECTIONS + 1; i < plant.startTimes.size(); ++i)
                TEST_ASSERT_TRUE_MESSAGE(plant.startTimes[i] - plant.startTimes[i - 1] >=
                                             ACTUATOR_ENC_CORRECTION_REFILL_MS - 20,
                                         label.c_str());
            TEST_ASSERT_TRUE_MESSAGE(actuator.hasTarget, label.c_str());  // held, not dropped
            // A new target gets a new budget.
            TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400 + error + 30, 1069)));
            const int startsBefore = plant.starts;
            run.until(3000);
            TEST_ASSERT_TRUE_MESSAGE(plant.starts > startsBefore, label.c_str());
        }
}

// Round-2 review F2: a stand target held for a minute (the same T re-sent
// every 50 ms) under a 10-edge sag every 6 s is corrected after every sag,
// not only the first five: the spent correction budget refills one start per
// ACTUATOR_ENC_CORRECTION_REFILL_MS.
static void test_a_long_hold_is_corrected_after_every_sag()
{
    for (int sag : {10, 20})
    {
        now = 0;
        LinearActuator actuator = makeHall(0, 1069);
        JointPlant plant;
        plant.x = 500;
        g_fakeHallCount[0] = -500;
        const float t = targetFraction(500, 1069);
        TEST_ASSERT_TRUE(actuator.setTarget(t));
        const int target = actuator.currentTarget;
        Run run(actuator, plant, 10);
        for (int n = 0; n < 10; ++n)
        {
            for (int i = 0; i < 120; ++i)  // 6 s, the T re-sent every 50 ms
            {
                run.until(50);
                actuator.setTarget(t);
            }
            const std::string label = "sag " + std::to_string(sag) + " #" + std::to_string(n) + ": x " +
                std::to_string(plant.x);
            TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - target) < ACTUATOR_ENC_ERR_DEADBAND_EDGES, label.c_str());
            plant.x -= sag;  // the load pushes it down
        }
    }
}

// Host review round 3, B5 (mutant A5): a target move by the hold band or
// more gives the spent correction budget back at once (no 2 s wait).
static void test_a_target_move_resets_the_correction_budget()
{
    now = 0;
    LinearActuator actuator = makeHall(0, 1069);
    JointPlant plant;
    plant.x = 400;
    plant.fixedCoast = 2.0;
    plant.springBack = 8.0;
    plant.springDelayMs = 50;
    g_fakeHallCount[0] = -400;
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(420, 1069)));
    Run run(actuator, plant, 10);
    run.until(1500);  // the budget is spent within 1.5 s
    const int spent = plant.starts;
    TEST_ASSERT_TRUE(spent >= ACTUATOR_ENC_MAX_CORRECTIONS);
    // Within the refill window the error is held off...
    run.until(200);
    TEST_ASSERT_EQUAL_INT(spent, plant.starts);
    // ...but a target moved by 8 or more starts a correction at once.
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(420 + ACTUATOR_ENC_ERR_DEADBAND_EDGES + 2, 1069)));
    run.until(100);
    TEST_ASSERT_TRUE_MESSAGE(plant.starts > spent, std::to_string(plant.starts).c_str());
    // Round-3 review F3: the whole budget is back, not just one start (dropping only the
    // count reset, or only the settled reset, would give one start and then hold).
    run.until(1400);
    TEST_ASSERT_TRUE_MESSAGE(plant.starts >= spent + ACTUATOR_ENC_MAX_CORRECTIONS,
                             (std::to_string(spent) + " then " + std::to_string(plant.starts)).c_str());
}

// Round-3 review F3: a target moved by the hold band or more re-arms a settled
// joint from the stop band, not the hold band: a joint resting 3 edges past
// its old target, sent a target 8 further on (a new error of 5), drives at once.
static void test_a_target_move_starts_a_correction_from_the_stop_band()
{
    now = 0;
    LinearActuator actuator = makeHall(0, 1069);
    JointPlant plant;
    plant.x = 403;
    g_fakeHallCount[0] = -403;
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400, 1069)));  // error -3: inside the stop band
    Run run(actuator, plant, 10);
    run.until(300);
    TEST_ASSERT_EQUAL_INT(0, plant.starts);
    TEST_ASSERT_TRUE(actuator.encSettled);
    TEST_ASSERT_TRUE(actuator.setTarget(targetFraction(400 + ACTUATOR_ENC_ERR_DEADBAND_EDGES, 1069)));  // error 5
    run.until(200);
    TEST_ASSERT_EQUAL_INT(1, plant.starts);
    TEST_ASSERT_TRUE_MESSAGE(std::fabs(plant.x - actuator.currentTarget) < ACTUATOR_ENC_STOP_EDGES + 1,
                             std::to_string(plant.x).c_str());
}

// Host review round 3 addition: each quiet stop (the T stall guard's slow
// window: PWM above the drive floor, under 60, no progress for 3 s) prints
// exactly one "WARN T quiet stop <joint> err <n> tgt <t>" line from the board
// that stopped. A re-sent identical T after it (held by the latch) prints none;
// a different target re-arms the guard, and its own quiet stop prints a second
// line. A follower holds the line for its status-line window (item 10).
static void test_each_quiet_stop_prints_one_warn_line()
{
    Board board;
    board.boot(ROLE_FRONT);
    g_fakeHallCount[1] = -400;  // FLHL at x = 400; it never moves (blocked)
    now = 10000;
    board.applyT("FLHL", targetFraction(425, CAL_HIP_STROKE_EDGES));  // error 25: PWM under 60
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    auto runFed = [&](uint32_t ms) {
        for (uint32_t elapsed = 0; elapsed < ms; elapsed += 10)
        {
            now += 10;
            if (elapsed % 300 == 0) board.manager.noteHostCommand('C');  // the keep-alive
            board.manager.updateAll();
        }
    };
    runFed(2900);
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(0, countOf(board.output.output, "WARN"));
    runFed(400);
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(0, countOf(board.output.output, "ERR"));
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "WARN T quiet stop FLHL err 25 tgt 425\n"));
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "WARN"));

    // The same T re-sent (a held key, a streaming host): held, no line.
    for (int i = 0; i < 10; ++i)
    {
        board.applyT("FLHL", targetFraction(425, CAL_HIP_STROKE_EDGES));
        runFed(300);
    }
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "WARN"));

    // A different target re-arms; its own quiet stop prints a second line.
    board.applyT("FLHL", targetFraction(445, CAL_HIP_STROKE_EDGES));  // error 45
    TEST_ASSERT_TRUE(board.acts[1]->hasTarget);
    runFed(3400);
    TEST_ASSERT_FALSE(board.acts[1]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "WARN T quiet stop FLHL err 45 tgt 445\n"));
    TEST_ASSERT_EQUAL_UINT(2, countOf(board.output.output, "WARN"));
    TEST_ASSERT_EQUAL_UINT(0, countOf(board.output.output, "ERR"));

    // A target below the joint gives a negative error.
    board.applyT("FLHL", targetFraction(380, CAL_HIP_STROKE_EDGES));  // error -20
    runFed(3400);
    TEST_ASSERT_EQUAL_UINT(1, countOf(board.output.output, "WARN T quiet stop FLHL err -20 tgt 380\n"));
    TEST_ASSERT_EQUAL_UINT(3, countOf(board.output.output, "WARN"));
    g_fakeHallCount[1] = 0;

    // A follower: the line waits for its window, then goes out once.
    Board follower;
    follower.boot(ROLE_LEFT);
    g_fakeHallCount[4] = -400;  // FRHL at x = 400
    now = 50000;
    follower.applyT("FRHL", targetFraction(425, CAL_HIP_STROKE_EDGES));
    Print telemetry;
    for (uint32_t elapsed = 0; elapsed < 3400 && follower.acts[4]->hasTarget; elapsed += 10)
    {
        now += 10;
        if (elapsed % 300 == 0) follower.manager.noteHostCommand('C');
        follower.manager.printTelemetry(telemetry);  // every pass carries telemetry: never the window
        follower.manager.updateAll();
    }
    TEST_ASSERT_FALSE(follower.acts[4]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(0, countOf(follower.output.output, "WARN"));
    TEST_ASSERT_TRUE(follower.acts[4]->encFlags & ACTUATOR_FLAG_WARN_QUIET_STOP);
    now += CAL_FOLLOWER_LINE_WINDOW_START_MS;
    follower.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(1, countOf(follower.output.output, "WARN T quiet stop FRHL err 25 tgt 425\n"));
    now += 10;
    follower.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(1, countOf(follower.output.output, "WARN"));
    g_fakeHallCount[4] = 0;

    // Item 10: joints that stop in the same pass print one line per pass, so a
    // follower never bursts six of them (about 260 B) into the leader's ring.
    Board both;
    both.boot(ROLE_FRONT);
    g_fakeHallCount[1] = -400;  // FLHL at x = 400
    g_fakeHallCount[4] = -400;  // FRHL at x = 400
    now = 90000;
    Command pair[2] = {{"FLHL", static_cast<float>(targetFraction(425, CAL_HIP_STROKE_EDGES))},
                       {"FRHL", static_cast<float>(targetFraction(430, CAL_HIP_STROKE_EDGES))}};
    both.manager.noteHostCommand('T');
    both.manager.applyCommands(pair, 2);
    for (uint32_t elapsed = 0; elapsed < 3400 && (both.acts[1]->hasTarget || both.acts[4]->hasTarget); elapsed += 10)
    {
        now += 10;
        if (elapsed % 300 == 0) both.manager.noteHostCommand('C');
        both.manager.updateAll();
    }
    TEST_ASSERT_FALSE(both.acts[1]->hasTarget);
    TEST_ASSERT_FALSE(both.acts[4]->hasTarget);
    TEST_ASSERT_EQUAL_UINT(1, countOf(both.output.output, "WARN"));  // the pass both stopped in
    now += 10;
    both.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(1, countOf(both.output.output, "WARN T quiet stop FLHL err 25 tgt 425\n"));
    TEST_ASSERT_EQUAL_UINT(1, countOf(both.output.output, "WARN T quiet stop FRHL err 30 tgt 430\n"));
    now += 10;
    both.manager.updateAll();
    TEST_ASSERT_EQUAL_UINT(2, countOf(both.output.output, "WARN"));
    g_fakeHallCount[1] = 0;
    g_fakeHallCount[4] = 0;
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(test_stuck_joint_trips_err_stall_on_time_at_any_loop_rate);
    RUN_TEST(test_loaded_breakaway_does_not_trip_err_stall);
    RUN_TEST(test_ramp_catch_up_is_capped);
    RUN_TEST(test_large_errors_keep_pwm_equal_to_the_error);
    RUN_TEST(test_small_errors_are_corrected_without_hunting);
    RUN_TEST(test_no_limit_cycle_with_the_runs_worst_coast);
    RUN_TEST(test_loaded_sag_ends_in_the_quiet_stop_with_its_home_kept);
    RUN_TEST(test_a_stop_target_cuts_the_drive_at_once);
    RUN_TEST(test_watchdog_trips_latches_and_rearms_on_h);
    RUN_TEST(test_watchdog_needs_a_live_joint_and_respects_the_keepalive);
    RUN_TEST(test_watchdog_status_line);
    RUN_TEST(test_cut_short_t_line_is_refused);
    RUN_TEST(test_x1_hip_limit_refuses_past_760_and_passes_pose_a_and_the_plan);
    RUN_TEST(test_clamped_targets_are_reported);
    RUN_TEST(test_follower_output_window);
    RUN_TEST(test_a_reversal_goes_through_a_stop);
    RUN_TEST(test_a_push_after_rest_is_corrected_after_a_reversal);
    RUN_TEST(test_a_latched_leader_holds_its_followers);
    RUN_TEST(test_a_follower_trip_stops_the_leader);
    RUN_TEST(test_each_refused_joint_gets_its_line);
    RUN_TEST(test_a_spring_back_plant_cannot_hunt);
    RUN_TEST(test_alternating_refusals_print_once_per_joint);
    RUN_TEST(test_a_relaxing_joint_stops_restarting);
    RUN_TEST(test_a_long_hold_is_corrected_after_every_sag);
    RUN_TEST(test_a_target_move_resets_the_correction_budget);
    RUN_TEST(test_a_target_move_starts_a_correction_from_the_stop_band);
    RUN_TEST(test_each_quiet_stop_prints_one_warn_line);
    return UNITY_END();
}
