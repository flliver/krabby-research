// The calibration command glue arduino.ino runs (and the host sim shares):
// C dispatch by role, the H/J/B/T abort, and when V may query the followers.

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "unity.h"

#include "src/actuator/calibration_command_dispatch.h"

namespace
{

struct FakeSink final : public CalibrationTextSink
{
    std::string text;

    void printFlash(const char *value) override { text += value; }
    void printText(const char *value) override { text += value; }
    void printNumber(long value) override { text += std::to_string(value); }
    void printChar(char value) override { text += value; }
    void endLine() override { text += '\n'; }
};

struct FakeHooks final : public RobotCalibrationHooks
{
    FakeSink usb;
    FakeSink left;
    FakeSink right;  // both followers linked: a SWEEP is refused with only one
    std::vector<std::pair<uint8_t, int>> localStarts;
    std::vector<char> localAborts;
    bool localRunning = false;

    uint32_t nowMs() override { return 0; }
    CalibrationTextSink &out() override { return usb; }
    const char *localRoleLabel() override { return "FRONT"; }
    CalibrationTextSink *followerLink(BoardRole role) override
    {
        if (role == ROLE_LEFT) return &left;
        return role == ROLE_RIGHT ? &right : nullptr;
    }
    bool startLocalPass(uint8_t pass, int pwm) override
    {
        localStarts.push_back(std::make_pair(pass, pwm));
        localRunning = true;
        return true;
    }
    bool isLocalRunning() override { return localRunning; }
    LegCalibrationOutcome localOutcome() override { return LegCalibrationOutcome::Running; }
    void printLocalFailure(CalibrationTextSink &) override {}
    void abortLocal(char cause) override
    {
        localAborts.push_back(cause);
        localRunning = false;
    }
    void stopLocalMotors() override {}
};

// Stands in for ActuatorManager.
struct FakeBoard
{
    bool calibrating = false;
    std::vector<std::pair<uint8_t, int>> starts;
    std::vector<char> aborts;

    std::string commands;  // noteHostCommand's letters, in order
    bool watchdogStopped = false;
    std::vector<uint8_t> legs;  // setCalibrationLegs's masks, in order
    CalibrationTextSink *leftLink = nullptr;
    CalibrationTextSink *rightLink = nullptr;
    int linkSets = 0;

    void noteHostCommand(char command)
    {
        commands += command;
        if (command == 'H')
            watchdogStopped = false;
    }
    bool isWatchdogStopped() const { return watchdogStopped; }
    void printWatchdogStatus(CalibrationTextSink &out)
    {
        out.printFlash("WDOG test");
        out.endLine();
    }
    void setCalibrationLegs(uint8_t mask) { legs.push_back(mask); }
    void setFollowerLinks(CalibrationTextSink *left, CalibrationTextSink *right)
    {
        leftLink = left;
        rightLink = right;
        ++linkSets;
    }
    bool isCalibrating() const { return calibrating; }
    bool startCalibration(uint8_t passes, int pwm)
    {
        starts.push_back(std::make_pair(passes, pwm));
        calibrating = true;
        return true;
    }
    bool abortCalibration(char cause)
    {
        aborts.push_back(cause);
        const bool wasCalibrating = calibrating;
        calibrating = false;
        return wasCalibrating;
    }
};

const ActuatorCalibrationRequest kSweep120 = {CAL_PASS_SWEEP, 120, 0};

}  // namespace

// hall_hw.h, for RobotCalibrationHooks::hasQuadratureHall(): a leader without
// quadrature halls, which never asks its followers for SENS lines.
bool hallHwHasQuadrature() { return false; }

// A board that has run a loop pass (an unstamped board judges every C cut).
void setUp() { noteLoopActivity(0); }
void tearDown() {}

static void test_leader_roles()
{
    TEST_ASSERT_TRUE(isCalibrationLeaderRole(ROLE_FRONT));
    TEST_ASSERT_TRUE(isCalibrationLeaderRole(ROLE_UNKNOWN));  // single-board bench
    TEST_ASSERT_FALSE(isCalibrationLeaderRole(ROLE_LEFT));
    TEST_ASSERT_FALSE(isCalibrationLeaderRole(ROLE_RIGHT));
}

static void test_leader_run_starts_the_robot_and_never_the_board_directly()
{
    for (const BoardRole role : {ROLE_FRONT, ROLE_UNKNOWN})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::Run, kSweep120, out,
            robot, hooks, board);
        TEST_ASSERT_TRUE(robot.isActive());
        TEST_ASSERT_EQUAL_STRING("CAL ROBOT START pwm=120 passes=SWEEP legs=FL,FR,RL,ML,RR,MR\n", hooks.usb.text.c_str());
        TEST_ASSERT_EQUAL_STRING("H\n", hooks.left.text.c_str());
        TEST_ASSERT_EQUAL_UINT(1, hooks.localStarts.size());
        TEST_ASSERT_TRUE(board.starts.empty());
        TEST_ASSERT_TRUE(out.text.empty());

        // A second C while it runs is the robot's BUSY.
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::Run, kSweep120, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING(
            "CAL ROBOT START pwm=120 passes=SWEEP legs=FL,FR,RL,ML,RR,MR\nCAL ROBOT BUSY\n", hooks.usb.text.c_str());
        TEST_ASSERT_EQUAL_UINT(1, hooks.localStarts.size());
    }
}

static void test_follower_run_starts_its_own_passes_or_answers_busy()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    dispatchActuatorCalibrationCommand(ROLE_LEFT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_FALSE(robot.isActive());
    TEST_ASSERT_EQUAL_UINT(1, board.starts.size());
    TEST_ASSERT_EQUAL_UINT(CAL_PASS_SWEEP, board.starts[0].first);
    TEST_ASSERT_EQUAL_INT(120, board.starts[0].second);
    TEST_ASSERT_TRUE(out.text.empty());
    TEST_ASSERT_TRUE(hooks.usb.text.empty());
    TEST_ASSERT_TRUE(hooks.left.text.empty());  // followers never forward

    dispatchActuatorCalibrationCommand(ROLE_LEFT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_EQUAL_STRING("CAL LEFT BUSY\n", out.text.c_str());
    TEST_ASSERT_EQUAL_UINT(1, board.starts.size());
}

static void test_invalid_command_reports_usage_and_moves_nothing()
{
    const std::pair<BoardRole, const char *> cases[] = {
        {ROLE_FRONT, "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm 110-150, LEGS like FL,RR\n"},
        {ROLE_UNKNOWN, "CAL ROBOT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm 110-150, LEGS like FL,RR\n"},
        {ROLE_RIGHT, "CAL RIGHT ERROR usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm 110-150, LEGS like FL,RR\n"},
    };
    for (const auto &entry : cases)
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(entry.first, ActuatorCalibrationCommandKind::Invalid, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING(entry.second, out.text.c_str());
        TEST_ASSERT_FALSE(robot.isActive());
        TEST_ASSERT_TRUE(board.starts.empty());
        TEST_ASSERT_TRUE(hooks.localStarts.empty());
        TEST_ASSERT_TRUE(hooks.left.text.empty());
    }
}

static void test_power_sensor_command_is_not_handled_here()
{
    for (const BoardRole role : {ROLE_FRONT, ROLE_LEFT})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::PowerSensor, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_TRUE(out.text.empty());
        TEST_ASSERT_TRUE(hooks.usb.text.empty());
        TEST_ASSERT_FALSE(robot.isActive());
        TEST_ASSERT_TRUE(board.starts.empty());
    }
}

static void test_abort_stops_the_robot_then_the_board()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    // Idle: both are asked, nothing is printed.
    abortBoardCalibrationForCommand(robot, hooks, board, 'T');
    TEST_ASSERT_EQUAL_UINT(1, board.aborts.size());
    TEST_ASSERT_TRUE(hooks.usb.text.empty());

    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    hooks.left.text.clear();
    abortBoardCalibrationForCommand(robot, hooks, board, 'B');
    TEST_ASSERT_FALSE(robot.isActive());
    TEST_ASSERT_EQUAL_STRING("H\n", hooks.left.text.c_str());
    TEST_ASSERT_EQUAL_UINT(1, hooks.localAborts.size());
    TEST_ASSERT_EQUAL_INT('B', hooks.localAborts[0]);
    TEST_ASSERT_EQUAL_UINT(2, board.aborts.size());
    TEST_ASSERT_EQUAL_INT('B', board.aborts[1]);
    TEST_ASSERT_TRUE(hooks.usb.text.find("CAL ROBOT ABORTED B\n") != std::string::npos);

    // A follower: its robot sequence is idle, its own pass stops.
    FakeBoard follower;
    RobotCalibration followerRobot;
    follower.startCalibration(CAL_PASS_ALL, CAL_DEFAULT_PWM);
    abortBoardCalibrationForCommand(followerRobot, hooks, follower, 'H');
    TEST_ASSERT_FALSE(follower.isCalibrating());
    TEST_ASSERT_EQUAL_INT('H', follower.aborts[0]);
}

static void test_version_query_skips_followers_while_calibrating()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    TEST_ASSERT_TRUE(shouldQueryFollowerVersions(robot));
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_FALSE(shouldQueryFollowerVersions(robot));
    robot.abort(hooks, 'H');
    TEST_ASSERT_TRUE(shouldQueryFollowerVersions(robot));
}

// ---- fw3 ----

static void test_every_c_kind_notes_the_host_command_once()
{
    const ActuatorCalibrationCommandKind kinds[] = {
        ActuatorCalibrationCommandKind::Run,
        ActuatorCalibrationCommandKind::Invalid,
        ActuatorCalibrationCommandKind::KeepAlive,
        ActuatorCalibrationCommandKind::WatchdogStatus,
    };
    for (const BoardRole role : {ROLE_FRONT, ROLE_UNKNOWN, ROLE_LEFT, ROLE_RIGHT})
    {
        for (const ActuatorCalibrationCommandKind kind : kinds)
        {
            FakeHooks hooks;
            FakeBoard board;
            RobotCalibration robot;
            FakeSink out;
            dispatchActuatorCalibrationCommand(role, kind, kSweep120, out, robot, hooks, board);
            TEST_ASSERT_EQUAL_STRING("C", board.commands.c_str());
        }
    }
}

static void test_abort_notes_the_command_letter()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    abortBoardCalibrationForCommand(robot, hooks, board, 'T');
    TEST_ASSERT_EQUAL_STRING("T", board.commands.c_str());
    abortBoardCalibrationForCommand(robot, hooks, board, 'B');
    abortBoardCalibrationForCommand(robot, hooks, board, 'J');
    board.watchdogStopped = true;
    abortBoardCalibrationForCommand(robot, hooks, board, 'H');
    TEST_ASSERT_EQUAL_STRING("TBJH", board.commands.c_str());
    TEST_ASSERT_FALSE(board.watchdogStopped);  // H re-arms the watchdog
}

// Every command line hands the board its follower links (where a leader
// sends its followers H when it refuses a line whole or its watchdog stops
// the robot).
static void test_t_hands_the_board_its_follower_links()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    abortBoardCalibrationForCommand(robot, hooks, board, 'T');
    TEST_ASSERT_EQUAL_INT(1, board.linkSets);
    TEST_ASSERT_TRUE(board.leftLink == &hooks.left);
    TEST_ASSERT_TRUE(board.rightLink == &hooks.right);
    for (char command : {'B', 'J', 'H'})
        abortBoardCalibrationForCommand(robot, hooks, board, command);
    TEST_ASSERT_EQUAL_INT(4, board.linkSets);
    FakeSink out;
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::KeepAlive, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_EQUAL_INT(5, board.linkSets);
}

static void test_keep_alive_is_relayed_by_a_leader_only()
{
    for (const BoardRole role : {ROLE_FRONT, ROLE_UNKNOWN})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::KeepAlive, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_TRUE(out.text.empty());
        TEST_ASSERT_TRUE(hooks.usb.text.empty());
        TEST_ASSERT_EQUAL_STRING("C KA\n", hooks.left.text.c_str());
        TEST_ASSERT_EQUAL_STRING("C KA\n", hooks.right.text.c_str());
        TEST_ASSERT_FALSE(robot.isActive());
        TEST_ASSERT_TRUE(board.starts.empty());
    }
    for (const BoardRole role : {ROLE_LEFT, ROLE_RIGHT})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::KeepAlive, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_TRUE(out.text.empty());
        TEST_ASSERT_TRUE(hooks.usb.text.empty());
        TEST_ASSERT_TRUE(hooks.left.text.empty());
        TEST_ASSERT_TRUE(hooks.right.text.empty());
    }
}

static void test_keep_alive_does_not_stop_a_running_calibration()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_TRUE(robot.isActive());
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::KeepAlive, kSweep120,
        out, robot, hooks, board);
    TEST_ASSERT_TRUE(robot.isActive());
    TEST_ASSERT_TRUE(hooks.localAborts.empty());
    TEST_ASSERT_TRUE(board.aborts.empty());
}

static void test_watchdog_status_prints_and_the_leader_relays()
{
    for (const BoardRole role : {ROLE_FRONT, ROLE_UNKNOWN})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::WatchdogStatus, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING("WDOG test\n", out.text.c_str());
        TEST_ASSERT_EQUAL_STRING("C WDOG\n", hooks.left.text.c_str());
        TEST_ASSERT_EQUAL_STRING("C WDOG\n", hooks.right.text.c_str());
        TEST_ASSERT_TRUE(hooks.usb.text.empty());
    }
    for (const BoardRole role : {ROLE_LEFT, ROLE_RIGHT})
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::WatchdogStatus, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING("WDOG test\n", out.text.c_str());
        TEST_ASSERT_TRUE(hooks.left.text.empty());
        TEST_ASSERT_TRUE(hooks.right.text.empty());
    }
}

static void test_run_is_refused_while_the_watchdog_is_stopped()
{
    for (const BoardRole role : {ROLE_FRONT, ROLE_UNKNOWN})
    {
        FakeHooks hooks;
        FakeBoard board;
        board.watchdogStopped = true;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(role, ActuatorCalibrationCommandKind::Run, kSweep120, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING("CAL ROBOT ERROR watchdog stopped: send H first\n", out.text.c_str());
        TEST_ASSERT_FALSE(robot.isActive());
        TEST_ASSERT_TRUE(hooks.usb.text.empty());
        TEST_ASSERT_TRUE(hooks.left.text.empty());
        TEST_ASSERT_TRUE(hooks.localStarts.empty());
        TEST_ASSERT_TRUE(board.starts.empty());
        TEST_ASSERT_TRUE(board.legs.empty());
    }
    for (const std::pair<BoardRole, const char *> &entry : {
             std::make_pair(ROLE_LEFT, "CAL LEFT ERROR watchdog stopped: send H first\n"),
             std::make_pair(ROLE_RIGHT, "CAL RIGHT ERROR watchdog stopped: send H first\n")})
    {
        FakeHooks hooks;
        FakeBoard board;
        board.watchdogStopped = true;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(entry.first, ActuatorCalibrationCommandKind::Run, kSweep120,
            out, robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING(entry.second, out.text.c_str());
        TEST_ASSERT_TRUE(board.starts.empty());
        TEST_ASSERT_TRUE(board.legs.empty());
    }
}

static void test_leader_run_sets_its_own_legs_and_names_the_run_legs()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    const ActuatorCalibrationRequest request = {CAL_PASS_SEEK, 120, CAL_LEG_FL | CAL_LEG_RL};
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, request, out,
        robot, hooks, board);
    TEST_ASSERT_EQUAL_UINT(1, board.legs.size());
    TEST_ASSERT_EQUAL_UINT8(0x01, board.legs[0]);
    TEST_ASSERT_TRUE(robot.isActive());
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_FL | CAL_LEG_RL, robot.legs());
    TEST_ASSERT_EQUAL_STRING("CAL ROBOT START pwm=120 passes=SEEK legs=FL,RL\n", hooks.usb.text.c_str());
    TEST_ASSERT_TRUE(board.starts.empty());  // the robot starts the leader's pass, not the board
    TEST_ASSERT_EQUAL_UINT(1, hooks.localStarts.size());
}

static void test_leader_run_without_legs_selects_every_leg()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    TEST_ASSERT_EQUAL_UINT(1, board.legs.size());
    TEST_ASSERT_EQUAL_UINT8(0, board.legs[0]);
    TEST_ASSERT_EQUAL_UINT8(CAL_LEGS_ALL, robot.legs());
}

static void test_leader_run_while_busy_leaves_its_legs_alone()
{
    FakeHooks hooks;
    FakeBoard board;
    RobotCalibration robot;
    FakeSink out;
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
        robot, hooks, board);
    const ActuatorCalibrationRequest other = {CAL_PASS_SEEK, 120, CAL_LEG_FR};
    dispatchActuatorCalibrationCommand(ROLE_FRONT, ActuatorCalibrationCommandKind::Run, other, out,
        robot, hooks, board);
    TEST_ASSERT_EQUAL_UINT(1, board.legs.size());  // the running pass's legs are not changed
    TEST_ASSERT_TRUE(hooks.usb.text.find("CAL ROBOT BUSY\n") != std::string::npos);
}

static void test_follower_run_sets_its_legs_before_starting()
{
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        const ActuatorCalibrationRequest request = {CAL_PASS_SEEK, 120, CAL_LEG_ML};
        dispatchActuatorCalibrationCommand(ROLE_LEFT, ActuatorCalibrationCommandKind::Run, request, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_UINT(1, board.legs.size());
        TEST_ASSERT_EQUAL_UINT8(0x02, board.legs[0]);
        TEST_ASSERT_EQUAL_UINT(1, board.starts.size());
        TEST_ASSERT_TRUE(out.text.empty());
    }
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        const ActuatorCalibrationRequest request = {CAL_PASS_SWEEP, 130, CAL_LEG_RR | CAL_LEG_MR};
        dispatchActuatorCalibrationCommand(ROLE_RIGHT, ActuatorCalibrationCommandKind::Run, request, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_UINT(1, board.legs.size());
        TEST_ASSERT_EQUAL_UINT8(0x03, board.legs[0]);
        TEST_ASSERT_EQUAL_UINT(1, board.starts.size());
        TEST_ASSERT_EQUAL_INT(130, board.starts[0].second);
    }
    {
        // The follower's own request has no robot bits: it gets both legs.
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        dispatchActuatorCalibrationCommand(ROLE_LEFT, ActuatorCalibrationCommandKind::Run, kSweep120, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_UINT(1, board.legs.size());
        TEST_ASSERT_EQUAL_UINT8(0, board.legs[0]);
        TEST_ASSERT_EQUAL_UINT(1, board.starts.size());
    }
}

static void test_follower_refuses_a_leg_list_without_its_legs()
{
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        const ActuatorCalibrationRequest request = {CAL_PASS_SEEK, 120, CAL_LEG_FL};
        dispatchActuatorCalibrationCommand(ROLE_LEFT, ActuatorCalibrationCommandKind::Run, request, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING("CAL LEFT ERROR no leg of this board\n", out.text.c_str());
        TEST_ASSERT_TRUE(board.starts.empty());
        TEST_ASSERT_TRUE(board.legs.empty());
    }
    {
        FakeHooks hooks;
        FakeBoard board;
        RobotCalibration robot;
        FakeSink out;
        const ActuatorCalibrationRequest request = {CAL_PASS_SEEK, 120, CAL_LEG_RL | CAL_LEG_ML};
        dispatchActuatorCalibrationCommand(ROLE_RIGHT, ActuatorCalibrationCommandKind::Run, request, out,
            robot, hooks, board);
        TEST_ASSERT_EQUAL_STRING("CAL RIGHT ERROR no leg of this board\n", out.text.c_str());
        TEST_ASSERT_TRUE(board.starts.empty());
    }
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(test_leader_roles);
    RUN_TEST(test_leader_run_starts_the_robot_and_never_the_board_directly);
    RUN_TEST(test_follower_run_starts_its_own_passes_or_answers_busy);
    RUN_TEST(test_invalid_command_reports_usage_and_moves_nothing);
    RUN_TEST(test_power_sensor_command_is_not_handled_here);
    RUN_TEST(test_abort_stops_the_robot_then_the_board);
    RUN_TEST(test_version_query_skips_followers_while_calibrating);
    RUN_TEST(test_every_c_kind_notes_the_host_command_once);
    RUN_TEST(test_abort_notes_the_command_letter);
    RUN_TEST(test_t_hands_the_board_its_follower_links);
    RUN_TEST(test_keep_alive_is_relayed_by_a_leader_only);
    RUN_TEST(test_keep_alive_does_not_stop_a_running_calibration);
    RUN_TEST(test_watchdog_status_prints_and_the_leader_relays);
    RUN_TEST(test_run_is_refused_while_the_watchdog_is_stopped);
    RUN_TEST(test_leader_run_sets_its_own_legs_and_names_the_run_legs);
    RUN_TEST(test_leader_run_without_legs_selects_every_leg);
    RUN_TEST(test_leader_run_while_busy_leaves_its_legs_alone);
    RUN_TEST(test_follower_run_sets_its_legs_before_starting);
    RUN_TEST(test_follower_refuses_a_leg_list_without_its_legs);
    return UNITY_END();
}
