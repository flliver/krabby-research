#include <initializer_list>
#include <sstream>
#include <string>

#include "unity.h"

#include "src/cli/actuator_calibration_command.h"

namespace
{

struct FakeOutput final : public CalibrationTextSink
{
    std::string text;

    void printFlash(const char *value) override { text += value; }
    void printText(const char *value) override { text += value; }
    void printNumber(long value) override { text += std::to_string(value); }
    void printChar(char value) override { text += value; }
    void endLine() override { text += '\n'; }
};

ActuatorCalibrationCommandKind parse(
    std::initializer_list<const char *> tokens,
    ActuatorCalibrationRequest &request)
{
    return parseActuatorCalibrationCommand(tokens.size(), tokens.begin(), request);
}

void assertRun(std::initializer_list<const char *> tokens, uint8_t passes, int pwm)
{
    ActuatorCalibrationRequest request = {0, 0, 0};
    TEST_ASSERT_EQUAL_INT(static_cast<int>(ActuatorCalibrationCommandKind::Run),
        static_cast<int>(parse(tokens, request)));
    TEST_ASSERT_EQUAL_UINT(passes, request.passes);
    TEST_ASSERT_EQUAL_INT(pwm, request.pwm);
}

void assertKind(std::initializer_list<const char *> tokens, ActuatorCalibrationCommandKind kind)
{
    ActuatorCalibrationRequest request = {0, 7, 0};
    TEST_ASSERT_EQUAL_INT(static_cast<int>(kind), static_cast<int>(parse(tokens, request)));
    TEST_ASSERT_EQUAL_INT(7, request.pwm);  // untouched unless Run
}

}  // namespace

void setUp() {}
void tearDown() {}

static void test_bare_and_explicit_forms_run()
{
    ActuatorCalibrationRequest request = {0, 0, 0};
    TEST_ASSERT_EQUAL_INT(static_cast<int>(ActuatorCalibrationCommandKind::Run),
        static_cast<int>(parseActuatorCalibrationCommand(0, nullptr, request)));
    TEST_ASSERT_EQUAL_UINT(CAL_PASS_ALL, request.passes);
    TEST_ASSERT_EQUAL_INT(CAL_DEFAULT_PWM, request.pwm);

    assertRun({"120"}, CAL_PASS_ALL, 120);
    assertRun({"SEEK"}, CAL_PASS_SEEK, CAL_DEFAULT_PWM);
    assertRun({"seek", "110"}, CAL_PASS_SEEK, 110);
    assertRun({"SWEEP"}, CAL_PASS_SWEEP, CAL_DEFAULT_PWM);
    assertRun({"Sweep", "150"}, CAL_PASS_SWEEP, 150);
    assertRun({"ACTUATOR"}, CAL_PASS_ALL, CAL_DEFAULT_PWM);
    assertRun({"actuator", "SEEK", "125"}, CAL_PASS_SEEK, 125);
    assertRun({"ACTUATOR", "0130"}, CAL_PASS_ALL, 130);
}

static void test_bad_pwm_and_extra_tokens_are_invalid()
{
    const ActuatorCalibrationCommandKind invalid = ActuatorCalibrationCommandKind::Invalid;
    assertKind({"109"}, invalid);
    assertKind({"40"}, invalid);  // the old minimum: stalls mid-stroke with no current signature
    assertKind({"80"}, invalid);
    assertKind({"151"}, invalid);
    assertKind({"0"}, invalid);
    assertKind({"-120"}, invalid);
    assertKind({"+120"}, invalid);
    assertKind({"120.5"}, invalid);
    assertKind({"12O"}, invalid);
    assertKind({"99999999999999999999"}, invalid);
    assertKind({"fast"}, invalid);
    assertKind({"SEEK", "SWEEP"}, invalid);
    assertKind({"SEEK", "120", "x"}, invalid);
    assertKind({"120", "SEEK"}, invalid);
    assertKind({"ACTUATOR", "ACTUATOR"}, invalid);
    assertKind({""}, invalid);
    ActuatorCalibrationRequest request = {0, 7, 0};
    TEST_ASSERT_EQUAL_INT(static_cast<int>(invalid),
        static_cast<int>(parseActuatorCalibrationCommand(1, nullptr, request)));

    int pwm = 5;
    TEST_ASSERT_FALSE(parseActuatorCalibrationPwm(nullptr, pwm));
    TEST_ASSERT_FALSE(parseActuatorCalibrationPwm("", pwm));
    TEST_ASSERT_EQUAL_INT(5, pwm);
    TEST_ASSERT_TRUE(parseActuatorCalibrationPwm("110", pwm));
    TEST_ASSERT_EQUAL_INT(110, pwm);
}

// The calibration PWM floor is 110 (owner decision F4): 110 is accepted, 109 is
// not, and both ends are the constants, not copies of them.
static void test_pwm_minimum_is_110()
{
    TEST_ASSERT_EQUAL_INT(110, CAL_PWM_MIN);
    TEST_ASSERT_EQUAL_INT(150, CAL_PWM_MAX);

    int pwm = 5;
    TEST_ASSERT_TRUE(parseActuatorCalibrationPwm("110", pwm));
    TEST_ASSERT_EQUAL_INT(110, pwm);
    pwm = 5;
    TEST_ASSERT_FALSE(parseActuatorCalibrationPwm("109", pwm));
    TEST_ASSERT_EQUAL_INT(5, pwm);

    assertRun({"110"}, CAL_PASS_ALL, 110);
    assertRun({"SWEEP", "110"}, CAL_PASS_SWEEP, 110);
    assertKind({"109"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"SEEK", "109"}, ActuatorCalibrationCommandKind::Invalid);
}

static void test_power_sensor_commands_are_left_to_the_power_parser()
{
    assertKind({"PWR_SENSE"}, ActuatorCalibrationCommandKind::PowerSensor);
    assertKind({"pwr_sense", "SHOW"}, ActuatorCalibrationCommandKind::PowerSensor);
    assertKind({"PWR_SENSE", "VOLTAGE", "26.5", "13.2"}, ActuatorCalibrationCommandKind::PowerSensor);
}

static void test_usage_text_names_the_bounds()
{
    FakeOutput out;
    printActuatorCalibrationUsage(out);
    TEST_ASSERT_EQUAL_STRING("usage: C [LEGS] [SEEK|SWEEP] [pwm], pwm 110-150, LEGS like FL,RR", out.text.c_str());
}

// ---- fw3 ----

static void assertLegs(std::initializer_list<const char *> tokens, uint8_t passes, int pwm, uint8_t legs)
{
    ActuatorCalibrationRequest request = {0xEE, 0, 0xEE};
    TEST_ASSERT_EQUAL_INT(static_cast<int>(ActuatorCalibrationCommandKind::Run),
        static_cast<int>(parse(tokens, request)));
    TEST_ASSERT_EQUAL_UINT(passes, request.passes);
    TEST_ASSERT_EQUAL_INT(pwm, request.pwm);
    TEST_ASSERT_EQUAL_UINT8(legs, request.legMask);
}

static void test_legs_token_selects_legs()
{
    assertLegs({"FL"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_FL);
    assertLegs({"fl,rr"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_FL | CAL_LEG_RR);
    assertLegs({"FR,FL"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_FL | CAL_LEG_FR);
    assertLegs({"FL,FR,RL,ML,RR,MR"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEGS_ALL);
    assertLegs({"mr,Rl,fR"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_MR | CAL_LEG_RL | CAL_LEG_FR);
    assertLegs({"FL,FL,FL"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_FL);
    assertLegs({"ACTUATOR", "ML"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, CAL_LEG_ML);
    assertLegs({"actuator", "FL,RR", "SEEK", "125"}, CAL_PASS_SEEK, 125, CAL_LEG_FL | CAL_LEG_RR);
    assertLegs({"FL,RR", "SWEEP", "150"}, CAL_PASS_SWEEP, 150, CAL_LEG_FL | CAL_LEG_RR);
    assertLegs({"RL", "SEEK"}, CAL_PASS_SEEK, CAL_DEFAULT_PWM, CAL_LEG_RL);
    assertLegs({"RL", "120"}, CAL_PASS_ALL, 120, CAL_LEG_RL);
}

static void test_no_legs_token_leaves_the_mask_zero()
{
    assertLegs({"SEEK"}, CAL_PASS_SEEK, CAL_DEFAULT_PWM, 0);
    assertLegs({"120"}, CAL_PASS_ALL, 120, 0);
    assertLegs({"ACTUATOR"}, CAL_PASS_ALL, CAL_DEFAULT_PWM, 0);
    assertLegs({"SWEEP", "110"}, CAL_PASS_SWEEP, 110, 0);

    // The bare command reports the request through its own branch; the mask is
    // never set by it, so a caller-initialized 0 stays 0.
    ActuatorCalibrationRequest request = {0, 0, 0};
    parseActuatorCalibrationCommand(0, nullptr, request);
    TEST_ASSERT_EQUAL_UINT8(0, request.legMask);
}

static void test_malformed_legs_tokens_are_invalid()
{
    const ActuatorCalibrationCommandKind invalid = ActuatorCalibrationCommandKind::Invalid;
    assertKind({"FL,"}, invalid);
    assertKind({",FL"}, invalid);
    assertKind({"FLX"}, invalid);
    assertKind({"F"}, invalid);
    assertKind({"XX"}, invalid);
    assertKind({"FL,,RR"}, invalid);
    assertKind({"FL", "RR"}, invalid);  // two tokens, not a comma list
    assertKind({"FRONT"}, invalid);
    assertKind({"FL,RR", "FL"}, invalid);
    assertKind({"SEEK", "FL"}, invalid);  // LEGS comes first
    assertKind({"FL;RR"}, invalid);
    assertKind({"FL,XX"}, invalid);
}

static void test_keep_alive_and_watchdog_status_tokens()
{
    assertKind({"KA"}, ActuatorCalibrationCommandKind::KeepAlive);
    assertKind({"ka"}, ActuatorCalibrationCommandKind::KeepAlive);
    assertKind({"Ka"}, ActuatorCalibrationCommandKind::KeepAlive);
    assertKind({"WDOG"}, ActuatorCalibrationCommandKind::WatchdogStatus);
    assertKind({"wdog"}, ActuatorCalibrationCommandKind::WatchdogStatus);

    assertKind({"KA", "SEEK"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"KA", "120"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"SEEK", "KA"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"ACTUATOR", "KA"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"WDOG", "SEEK"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"ACTUATOR", "WDOG"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"KAA"}, ActuatorCalibrationCommandKind::Invalid);
    assertKind({"WDOGS"}, ActuatorCalibrationCommandKind::Invalid);
}

static void test_request_is_untouched_unless_run()
{
    const std::initializer_list<std::initializer_list<const char *>> cases = {
        {"KA"}, {"WDOG"}, {"FLX"}, {"KA", "SEEK"}, {"FL,"}, {"SEEK", "999"}, {"PWR_SENSE"}};
    for (const auto &tokens : cases)
    {
        ActuatorCalibrationRequest request = {0x55, 777, 0x2A};
        parse(tokens, request);
        TEST_ASSERT_EQUAL_UINT8(0x55, request.passes);
        TEST_ASSERT_EQUAL_INT(777, request.pwm);
        TEST_ASSERT_EQUAL_UINT8(0x2A, request.legMask);
    }
}

static void test_board_legs_split_a_robot_mask()
{
    const uint8_t all = CAL_LEGS_ALL;
    TEST_ASSERT_EQUAL_UINT8(0x03, calibrationBoardLegs(all, 0));
    TEST_ASSERT_EQUAL_UINT8(0x03, calibrationBoardLegs(all, 1));
    TEST_ASSERT_EQUAL_UINT8(0x03, calibrationBoardLegs(all, 2));
    TEST_ASSERT_EQUAL_UINT8(0x01, calibrationBoardLegs(CAL_LEG_FL, 0));
    TEST_ASSERT_EQUAL_UINT8(0x02, calibrationBoardLegs(CAL_LEG_FR, 0));
    TEST_ASSERT_EQUAL_UINT8(0x00, calibrationBoardLegs(CAL_LEG_FL, 1));
    TEST_ASSERT_EQUAL_UINT8(0x01, calibrationBoardLegs(CAL_LEG_RL, 1));
    TEST_ASSERT_EQUAL_UINT8(0x02, calibrationBoardLegs(CAL_LEG_ML, 1));
    TEST_ASSERT_EQUAL_UINT8(0x00, calibrationBoardLegs(CAL_LEG_RL, 2));
    TEST_ASSERT_EQUAL_UINT8(0x01, calibrationBoardLegs(CAL_LEG_RR, 2));
    TEST_ASSERT_EQUAL_UINT8(0x02, calibrationBoardLegs(CAL_LEG_MR, 2));
    TEST_ASSERT_EQUAL_UINT8(0x03, calibrationBoardLegs(CAL_LEG_RR | CAL_LEG_MR, 2));
    TEST_ASSERT_EQUAL_UINT8(0x01, calibrationBoardLegs(CAL_LEG_FL | CAL_LEG_MR | CAL_LEG_RL, 1));
}

static std::string legsText(uint8_t mask)
{
    FakeOutput out;
    printCalibrationLegs(out, mask);
    return out.text;
}

static void test_print_calibration_legs()
{
    TEST_ASSERT_EQUAL_STRING("FL,FR,RL,ML,RR,MR", legsText(0).c_str());
    TEST_ASSERT_EQUAL_STRING("FL,FR,RL,ML,RR,MR", legsText(CAL_LEGS_ALL).c_str());
    TEST_ASSERT_EQUAL_STRING("FL", legsText(CAL_LEG_FL).c_str());
    TEST_ASSERT_EQUAL_STRING("MR", legsText(CAL_LEG_MR).c_str());
    TEST_ASSERT_EQUAL_STRING("FL,RR", legsText(CAL_LEG_RR | CAL_LEG_FL).c_str());
    TEST_ASSERT_EQUAL_STRING("FR,ML,MR", legsText(CAL_LEG_MR | CAL_LEG_FR | CAL_LEG_ML).c_str());
    TEST_ASSERT_EQUAL_STRING("RL,RR", legsText(CAL_LEG_RR | CAL_LEG_RL).c_str());
}

static void test_leg_bit_names()
{
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_FL, calibrationLegBit('F', 'L'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_FR, calibrationLegBit('F', 'R'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_RL, calibrationLegBit('R', 'L'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_ML, calibrationLegBit('M', 'L'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_RR, calibrationLegBit('R', 'R'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_MR, calibrationLegBit('M', 'R'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_ML, calibrationLegBit('m', 'l'));
    TEST_ASSERT_EQUAL_UINT8(CAL_LEG_FR, calibrationLegBit('f', 'r'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('X', 'X'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('F', 'F'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('L', 'F'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('K', 'A'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('M', 'M'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('\0', 'L'));
    TEST_ASSERT_EQUAL_UINT8(0, calibrationLegBit('F', ','));
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(test_bare_and_explicit_forms_run);
    RUN_TEST(test_bad_pwm_and_extra_tokens_are_invalid);
    RUN_TEST(test_pwm_minimum_is_110);
    RUN_TEST(test_power_sensor_commands_are_left_to_the_power_parser);
    RUN_TEST(test_usage_text_names_the_bounds);
    RUN_TEST(test_legs_token_selects_legs);
    RUN_TEST(test_no_legs_token_leaves_the_mask_zero);
    RUN_TEST(test_malformed_legs_tokens_are_invalid);
    RUN_TEST(test_keep_alive_and_watchdog_status_tokens);
    RUN_TEST(test_request_is_untouched_unless_run);
    RUN_TEST(test_board_legs_split_a_robot_mask);
    RUN_TEST(test_print_calibration_legs);
    RUN_TEST(test_leg_bit_names);
    return UNITY_END();
}
