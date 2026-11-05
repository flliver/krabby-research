#include "unity.h"

#include "src/power_safety/power_safety_controller.h"

struct FakeStorage
{
    PowerSafetyLatchRecord record = {0xFF, 0xFF, 0xFF};
    uint16_t writes = 0;

    void load(PowerSafetyLatchRecord &destination)
    {
        destination = record;
    }

    void writeRecord(const PowerSafetyLatchRecord &source)
    {
        record = source;
        ++writes;
    }

    void updateMagic(uint8_t magic)
    {
        record.magic = magic;
        ++writes;
    }
};

static FakeStorage storage;

static PowerSafetyLatchRecord latchRecord(PowerSafetyLatchValue value)
{
    return {
        EEPROM_POWER_SAFETY_MAGIC,
        EEPROM_POWER_SAFETY_SCHEMA,
        static_cast<uint8_t>(value),
    };
}

void setUp()
{
    storage = FakeStorage{};
}
void tearDown() {}

static void test_controller_records_only_valid_regions()
{
    PowerSafetyController controller;
    controller.handlePackReading(
        Volts(24.5f), true, 0);
    TEST_ASSERT_EQUAL_UINT8(
        PackVoltageRegion::Warn, controller.lastPackVoltageRegion());

    controller.handlePackReading(
        Volts(0.0f), false, 0);
    TEST_ASSERT_EQUAL_UINT8(
        PackVoltageRegion::Warn, controller.lastPackVoltageRegion());
    TEST_ASSERT_EQUAL_UINT16(0, controller.belowSoftTicks());
}

static void test_power_safety_operations_are_guarded()
{
    PowerSafetyController controller;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Rejected,
        controller.completeShutdown(storage, 0));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Rejected,
        controller.enterOperating(storage));

    controller.enterPoweringDown(storage);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyState::PoweringDown, controller.state());
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.completeShutdown(storage, 0));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Sleep, controller.state());

    controller.enterResuming(storage);
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Resuming, controller.state());
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.enterOperating(storage));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Operating, controller.state());
}

static void test_controller_owns_state_to_latch_mapping()
{
    PowerSafetyController controller;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.enterPoweringDown(storage));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchValue::Sleep, storage.record.value);
    const uint16_t lowVoltageWrites = storage.writes;

    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.completeShutdown(storage, 0));
    TEST_ASSERT_EQUAL_UINT16(lowVoltageWrites, storage.writes);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.enterResuming(storage));
    TEST_ASSERT_EQUAL_UINT16(lowVoltageWrites, storage.writes);

    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        controller.enterOperating(storage));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchValue::None, storage.record.value);

    PowerSafetyController overVoltage;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Applied,
        overVoltage.enterOverVoltageLockout(storage));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchValue::Sleep, storage.record.value);
}

static void test_rejected_transition_does_not_write()
{
    PowerSafetyController controller;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Rejected,
        controller.enterOperating(storage));
    TEST_ASSERT_EQUAL_UINT16(0, storage.writes);
}

static void test_restore_maps_owned_latch_to_stable_state()
{
    PowerSafetyController empty;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchLoadResult::Empty,
        empty.loadPowerSafetyStateFromLatch(storage, 100));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Operating, empty.state());
    TEST_ASSERT_TRUE(empty.isOrinPowerCommandedOn());

    storage = FakeStorage{};
    storage.record = latchRecord(PowerSafetyLatchValue::Sleep);
    PowerSafetyController sleeping;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchLoadResult::Loaded,
        sleeping.loadPowerSafetyStateFromLatch(storage, 100));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Sleep, sleeping.state());
    TEST_ASSERT_FALSE(sleeping.isOrinPowerCommandedOn());

    storage = FakeStorage{};
    storage.record = latchRecord(PowerSafetyLatchValue::Sleep);
    PowerSafetyController locked;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchLoadResult::Loaded,
        locked.loadPowerSafetyStateFromLatch(storage, 100));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyState::Sleep, locked.state());
    TEST_ASSERT_FALSE(locked.isOrinPowerCommandedOn());
}

static void test_corrupt_restore_repairs_to_fail_safe_sleep()
{
    storage.record = {
        EEPROM_POWER_SAFETY_MAGIC,
        EEPROM_POWER_SAFETY_SCHEMA,
        99,
    };
    PowerSafetyController controller;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchLoadResult::Corrupt,
        controller.loadPowerSafetyStateFromLatch(storage, 0));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Sleep, controller.state());
    TEST_ASSERT_FALSE(controller.isOrinPowerCommandedOn());
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchValue::Sleep, storage.record.value);
}

static void test_latched_boot_recheck_uses_the_pack_reading_path()
{
    storage.record = latchRecord(PowerSafetyLatchValue::Sleep);
    PowerSafetyController sleeping;
    sleeping.loadPowerSafetyStateFromLatch(storage, 0);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::BeginResume,
        sleeping.handlePackReading(
            Volts(26.5f), true, 1));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Sleep, sleeping.state());

    storage = FakeStorage{};
    storage.record = latchRecord(PowerSafetyLatchValue::Sleep);
    PowerSafetyController unsafeReset;
    unsafeReset.loadPowerSafetyStateFromLatch(storage, 0);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::OverVoltageShutdown,
        unsafeReset.handlePackReading(
            Volts(29.7f), true, 1));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyState::Sleep,
        unsafeReset.state());

    storage = FakeStorage{};
    storage.record = latchRecord(PowerSafetyLatchValue::Sleep);
    PowerSafetyController safeReset;
    safeReset.loadPowerSafetyStateFromLatch(storage, 0);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::BeginResume,
        safeReset.handlePackReading(
            Volts(26.5f), true, 1));
    TEST_ASSERT_EQUAL_UINT8(PowerSafetyState::Sleep, safeReset.state());
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyLatchValue::Sleep, storage.record.value);
}

static void test_over_voltage_lockout_cannot_be_cleared()
{
    PowerSafetyController controller;
    controller.enterOverVoltageLockout(storage);
    controller.enterSleep(storage, 0);
    controller.enterResuming(storage);
    controller.enterPoweringDown(storage);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Rejected,
        controller.enterOperating(storage));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyTransitionResult::Rejected,
        controller.completeShutdown(storage, 0));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyState::OverVoltageLockout, controller.state());
}

static void test_shutdown_ack_requires_a_live_graceful_transaction()
{
    PowerSafetyController controller;
    controller.armOrinCutoff(100);
    TEST_ASSERT_FALSE(controller.acceptShutdownAckIfExpected(1));

    controller.enterPoweringDown(storage);
    controller.markOrinPowerCut();
    TEST_ASSERT_FALSE(controller.acceptShutdownAckIfExpected(2));
    controller.markOrinPowerRestored();
    TEST_ASSERT_FALSE(controller.acceptShutdownAckIfExpected(3));
    controller.armOrinCutoff(100);
    TEST_ASSERT_TRUE(controller.acceptShutdownAckIfExpected(4));
    TEST_ASSERT_FALSE(controller.acceptShutdownAckIfExpected(5));
}

static void test_park_gate_tracks_power_safety_state()
{
    PowerSafetyController controller;
    TEST_ASSERT_FALSE(controller.shouldBlockActuatorCommands());
    controller.enterPoweringDown(storage);
    TEST_ASSERT_TRUE(controller.shouldBlockActuatorCommands());
    controller.enterSleep(storage, 0);
    TEST_ASSERT_TRUE(controller.shouldBlockActuatorCommands());
    controller.enterResuming(storage);
    TEST_ASSERT_FALSE(controller.shouldBlockActuatorCommands());
    controller.enterOverVoltageLockout(storage);
    TEST_ASSERT_TRUE(controller.shouldBlockActuatorCommands());
}

static void test_low_power_predicates_track_power_safety_state()
{
    PowerSafetyController controller;
    TEST_ASSERT_FALSE(controller.isNormalOperationSuspended());
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(UINT32_MAX));

    controller.enterPoweringDown(storage);
    TEST_ASSERT_FALSE(controller.isNormalOperationSuspended());
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(UINT32_MAX));

    controller.enterSleep(storage, 0);
    TEST_ASSERT_TRUE(controller.isNormalOperationSuspended());
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(
        POWER_RECOVERY_POLL_INTERVAL_MS - 1));
    TEST_ASSERT_TRUE(controller.isRecoveryPollDue(
        POWER_RECOVERY_POLL_INTERVAL_MS));

    controller.enterResuming(storage);
    TEST_ASSERT_FALSE(controller.isNormalOperationSuspended());
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(UINT32_MAX));

    controller.enterOverVoltageLockout(storage);
    TEST_ASSERT_TRUE(controller.isNormalOperationSuspended());
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(UINT32_MAX));
}

static void test_recovery_sample_restarts_poll_interval()
{
    const uint32_t sleepAt = 100;
    const uint32_t firstPollAt =
        sleepAt + POWER_RECOVERY_POLL_INTERVAL_MS;
    PowerSafetyController controller;
    controller.enterSleep(storage, sleepAt);

    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(firstPollAt - 1));
    TEST_ASSERT_TRUE(controller.isRecoveryPollDue(firstPollAt));

    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::None,
        controller.handlePackReading(
            Volts(0.0f), false, firstPollAt));
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(
        firstPollAt + POWER_RECOVERY_POLL_INTERVAL_MS - 1));
    TEST_ASSERT_TRUE(controller.isRecoveryPollDue(
        firstPollAt + POWER_RECOVERY_POLL_INTERVAL_MS));

    const uint32_t secondPollAt =
        firstPollAt + POWER_RECOVERY_POLL_INTERVAL_MS;
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::None,
        controller.handlePackReading(
            Volts(24.5f), true, secondPollAt));
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(
        secondPollAt + POWER_RECOVERY_POLL_INTERVAL_MS - 1));
}

static void test_recovery_poll_interval_handles_rollover()
{
    const uint32_t sleepAt = UINT32_MAX - 100;
    const uint32_t pollAt =
        sleepAt + POWER_RECOVERY_POLL_INTERVAL_MS;
    PowerSafetyController controller;
    controller.enterSleep(storage, sleepAt);

    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(pollAt - 1));
    TEST_ASSERT_TRUE(controller.isRecoveryPollDue(pollAt));
}

static void test_recovered_sample_stops_recovery_checks_when_resuming()
{
    PowerSafetyController controller;
    controller.enterSleep(storage, 0);
    const uint32_t pollAt = POWER_RECOVERY_POLL_INTERVAL_MS;

    TEST_ASSERT_TRUE(controller.isRecoveryPollDue(pollAt));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::BeginResume,
        controller.handlePackReading(
            Volts(26.5f), true, pollAt));
    controller.enterResuming(storage);
    TEST_ASSERT_FALSE(controller.isRecoveryPollDue(UINT32_MAX));
}

static void test_controller_records_the_latest_pack_sample()
{
    PowerSafetyController controller;
    controller.handlePackReading(Volts(26.5f), true, 0);

    TEST_ASSERT_EQUAL_FLOAT(26.5f, controller.lastPackVoltage().value());
    TEST_ASSERT_TRUE(controller.isLastPackReadingValid());

    controller.handlePackReading(Volts(0.0f), false, 0);
    TEST_ASSERT_EQUAL_FLOAT(0.0f, controller.lastPackVoltage().value());
    TEST_ASSERT_FALSE(controller.isLastPackReadingValid());
}

static void test_cutoff_deadline_tracks_ack_and_power_state()
{
    PowerSafetyController controller;
    controller.enterPoweringDown(storage);
    controller.armOrinCutoffIfNeeded(100);
    controller.armOrinCutoffIfNeeded(200);

    TEST_ASSERT_FALSE(
        controller.isShutdownCompletionDue(ORIN_FORCE_OFF_MS + 99));
    TEST_ASSERT_TRUE(
        controller.isShutdownCompletionDue(ORIN_FORCE_OFF_MS + 100));

    controller.armOrinCutoff(100);
    const uint32_t acknowledgedAt = 20100;
    TEST_ASSERT_TRUE(controller.acceptShutdownAckIfExpected(acknowledgedAt));
    TEST_ASSERT_FALSE(
        controller.isShutdownCompletionDue(
            acknowledgedAt + ORIN_ACKED_OFF_MS - 1));
    TEST_ASSERT_TRUE(
        controller.isShutdownCompletionDue(
            acknowledgedAt + ORIN_ACKED_OFF_MS));

    controller.markOrinPowerCut();
    TEST_ASSERT_FALSE(
        controller.isShutdownCompletionDue(UINT32_MAX));

    PowerSafetyController rollover;
    rollover.enterPoweringDown(storage);
    rollover.armOrinCutoff(UINT32_MAX - 200);
    const uint32_t rolloverAck = UINT32_MAX - 100;
    TEST_ASSERT_TRUE(rollover.acceptShutdownAckIfExpected(rolloverAck));
    TEST_ASSERT_FALSE(
        rollover.isShutdownCompletionDue(
            rolloverAck + ORIN_ACKED_OFF_MS - 1));
    TEST_ASSERT_TRUE(
        rollover.isShutdownCompletionDue(
            rolloverAck + ORIN_ACKED_OFF_MS));
}

static void test_voltage_actions_and_cutoff_deadline_resolve_once()
{
    const uint32_t armedAt = 100;
    const uint32_t dueAt = armedAt + ORIN_FORCE_OFF_MS;

    PowerSafetyController invalid;
    invalid.enterPoweringDown(storage);
    invalid.armOrinCutoff(armedAt);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::CompleteShutdown,
        invalid.handlePackReading(Volts(0.0f), false, dueAt));

    PowerSafetyController hardCut;
    hardCut.enterPoweringDown(storage);
    hardCut.armOrinCutoff(armedAt);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::CompleteShutdown,
        hardCut.handlePackReading(Volts(22.0f), true, dueAt));
    TEST_ASSERT_EQUAL_UINT8(
        PackVoltageRegion::HardCut, hardCut.lastPackVoltageRegion());

    PowerSafetyController recovery;
    recovery.enterSleep(storage, 0);
    recovery.armOrinCutoff(armedAt);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::BeginResume,
        recovery.handlePackReading(Volts(26.5f), true, dueAt));

    PowerSafetyController overVoltage;
    overVoltage.enterPoweringDown(storage);
    overVoltage.armOrinCutoff(armedAt);
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::OverVoltageShutdown,
        overVoltage.handlePackReading(Volts(29.61f), true, dueAt));
}

static void test_direct_hard_cut_keeps_its_cutoff_deadline()
{
    const uint32_t hardCutAt = 100;
    PowerSafetyController controller;
    for (uint8_t tick = 1; tick < HARD_CUT_DEBOUNCE_TICKS; ++tick)
        TEST_ASSERT_EQUAL_UINT8(
            PowerSafetyAction::None,
            controller.handlePackReading(Volts(22.0f), true, hardCutAt));
    TEST_ASSERT_EQUAL_UINT8(
        PowerSafetyAction::BeginHardCutShutdown,
        controller.handlePackReading(
            Volts(22.0f), true, hardCutAt));
    TEST_ASSERT_EQUAL_UINT16(HARD_CUT_DEBOUNCE_TICKS, controller.belowHardTicks());

    controller.armOrinCutoffIfNeeded(hardCutAt);
    controller.enterSleep(storage, hardCutAt);
    TEST_ASSERT_FALSE(
        controller.isShutdownCompletionDue(
            hardCutAt + ORIN_FORCE_OFF_MS - 1));
    TEST_ASSERT_TRUE(
        controller.isShutdownCompletionDue(
            hardCutAt + ORIN_FORCE_OFF_MS));
}

static void test_controller_tracks_status_led_state()
{
    PowerSafetyController controller;
    TEST_ASSERT_FALSE(controller.isStatusLedOn());

    controller.setStatusLed(true);
    TEST_ASSERT_TRUE(controller.isStatusLedOn());

    controller.setStatusLed(false);
    TEST_ASSERT_FALSE(controller.isStatusLedOn());
}

int main()
{
    UNITY_BEGIN();
    RUN_TEST(test_controller_records_only_valid_regions);
    RUN_TEST(test_power_safety_operations_are_guarded);
    RUN_TEST(test_controller_owns_state_to_latch_mapping);
    RUN_TEST(test_rejected_transition_does_not_write);
    RUN_TEST(test_restore_maps_owned_latch_to_stable_state);
    RUN_TEST(test_corrupt_restore_repairs_to_fail_safe_sleep);
    RUN_TEST(test_latched_boot_recheck_uses_the_pack_reading_path);
    RUN_TEST(test_over_voltage_lockout_cannot_be_cleared);
    RUN_TEST(test_shutdown_ack_requires_a_live_graceful_transaction);
    RUN_TEST(test_park_gate_tracks_power_safety_state);
    RUN_TEST(test_low_power_predicates_track_power_safety_state);
    RUN_TEST(test_recovery_sample_restarts_poll_interval);
    RUN_TEST(test_recovery_poll_interval_handles_rollover);
    RUN_TEST(test_recovered_sample_stops_recovery_checks_when_resuming);
    RUN_TEST(test_controller_records_the_latest_pack_sample);
    RUN_TEST(test_cutoff_deadline_tracks_ack_and_power_state);
    RUN_TEST(test_voltage_actions_and_cutoff_deadline_resolve_once);
    RUN_TEST(test_direct_hard_cut_keeps_its_cutoff_deadline);
    RUN_TEST(test_controller_tracks_status_led_state);
    return UNITY_END();
}
