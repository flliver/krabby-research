#pragma once

#include <stdint.h>

// Host-silence watchdog (fw3 item 2, the stand-test safety review's C1).
//
// Every board keeps one (ActuatorManager). It is fed by every command line
// that reaches src code: T, B, J and H (abortBoardCalibrationForCommand runs
// for each of them before the sketch reads the rest of the line) and every C
// line (dispatchActuatorCalibrationCommand), including the keep-alive `C KA`.
// The leader forwards T, B, J and H to its followers itself (frozen sketch)
// and relays `C KA` and `C WDOG` to them from src, so a follower sees the
// host's traffic one link later; a follower whose leader goes silent (a frozen
// or dead host, a pulled USB cable, a leader reset) is starved the same way.
//
// While any joint of the board has a T target or a nonzero jog, or (by
// default) a calibration pass runs, the board is "armed". Armed and fed no
// line for KRABBY_HOST_WATCHDOG_TIMEOUT_MS, it trips: the board aborts its
// calibration pass, stops every motor (PWM 0, EN low, targets and jogs
// cleared, homes kept) and prints one ERR WDOG line. It then stays latched:
// T, jogs and C runs are refused (each with a line) until an H reaches the
// board. On the leader that is the host's H; on a follower the leader's
// forwarded H, the H the robot calibration sends at its start, or the H a
// leader sends its followers when it boots.
//
// Safety settings are compile-time only (a runtime command may only make
// them stricter, and none is stored in EEPROM). The shipped defaults are the
// safer options; firmware/fixround-outputs/hallcal-<MMDD>/DECISIONS.md has
// the analysis and the alternatives:
//   KRABBY_HOST_WATCHDOG_ENABLED           1 (alternative 0: no watchdog)
//   KRABBY_HOST_WATCHDOG_TIMEOUT_MS        750 (alternative 1000)
//   KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION 1 (alternative 0: a calibration
//                                          pass runs on without a host)
#ifndef KRABBY_HOST_WATCHDOG_ENABLED
#define KRABBY_HOST_WATCHDOG_ENABLED 1
#endif
#ifndef KRABBY_HOST_WATCHDOG_TIMEOUT_MS
#define KRABBY_HOST_WATCHDOG_TIMEOUT_MS 750
#endif
#ifndef KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION
#define KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION 1
#endif

static constexpr bool HOST_WATCHDOG_ENABLED = KRABBY_HOST_WATCHDOG_ENABLED != 0;
static constexpr uint32_t HOST_WATCHDOG_TIMEOUT_MS = KRABBY_HOST_WATCHDOG_TIMEOUT_MS;
static constexpr bool HOST_WATCHDOG_COVERS_CALIBRATION = KRABBY_HOST_WATCHDOG_COVERS_CALIBRATION != 0;
// The keep-alive period a host must keep (documented in krabby_mcu.py,
// SETUP.md and GLOSSARY.md): with the 0.41 s worst host batch gap measured on
// the laptop, a host sending `C KA` at least this often never lets a board
// see more than about 0.6 s of silence (margins in DECISIONS.md).
static constexpr uint32_t HOST_WATCHDOG_KEEPALIVE_PERIOD_MS = 100;
// The calibration abort cause of a trip ("CAL <ROLE> ABORTED W"); on the
// leader also the cause through which a follower's trip stops the robot.
static constexpr char HOST_WATCHDOG_ABORT_CAUSE = 'W';

static_assert(HOST_WATCHDOG_TIMEOUT_MS >= 500 && HOST_WATCHDOG_TIMEOUT_MS <= 2000,
              "the watchdog timeout must cover the host's batch gaps and stay under 2 s");
static_assert(HOST_WATCHDOG_KEEPALIVE_PERIOD_MS * 4 < HOST_WATCHDOG_TIMEOUT_MS,
              "the keep-alive period must be well inside the watchdog timeout");

class HostWatchdog
{
public:
    // A command line from the host (or, on a follower, from its leader).
    void feed(uint32_t nowMs)
    {
        lastFedMs_ = nowMs;
        fed_ = true;
    }

    // An H line: a stop the host chose; it ends the latch.
    void rearm() { stopped_ = false; }

    // Latched without a silence of its own: the leader stops the robot as one
    // when a follower's watchdog trips (ActuatorManager::holdRobotForWatchdog).
    void latch() { stopped_ = true; }

    // True once, on the loop where an armed, unfed board trips. armed: a T
    // target, a nonzero jog or (when covered) a calibration pass is live.
    bool check(uint32_t nowMs, bool armed)
    {
        if (!HOST_WATCHDOG_ENABLED || !armed)
            return false;
        // Armed without any line this boot (a target set some other way, as
        // the host sim's API does): the silence counts from the arming.
        if (!fed_)
            feed(nowMs);
        if (nowMs - lastFedMs_ < HOST_WATCHDOG_TIMEOUT_MS)
            return false;
        stopped_ = true;
        silentMs_ = nowMs - lastFedMs_;
        // A latched board stays quiet until it is re-armed: the next trip
        // needs a new line.
        lastFedMs_ = nowMs;
        return true;
    }

    // Latched after a trip until an H (motion commands are refused).
    bool isStopped() const { return stopped_; }
    // The silence that caused the last trip.
    uint32_t lastSilenceMs() const { return silentMs_; }
    uint32_t lastFedMs() const { return lastFedMs_; }

private:
    uint32_t lastFedMs_ = 0;
    uint32_t silentMs_ = 0;
    bool fed_ = false;
    bool stopped_ = false;
};
